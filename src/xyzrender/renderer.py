"""SVG renderer for molecular structures."""

from __future__ import annotations

import copy
import html
import itertools
import logging
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING
from uuid import uuid4

import networkx as nx
import numpy as np

from xyzrender.align import apply_companion_pose
from xyzrender.cmap import colorbar_extra_width, colorbar_svg, validate_cmap_selection
from xyzrender.colors import (
    _FOG_NEAR,
    DEFAULT_ESP_PALETTE,
    WHITE,
    Color,
    blend_fog,
    fog_alpha,
    fog_target,
    get_band_colors,
    get_gradient_colors,
    resolve_color,
)
from xyzrender.config import bind_appearance, capture_hydrogen_visibility
from xyzrender.dens import dens_layers_svg
from xyzrender.hull import (
    get_convex_hull_edges_silhouette,
    get_ring_edges,
    get_ring_facets,
    get_silhouette_polygon,
    hull_facets_svg,
    normalize_hull_subsets,
)
from xyzrender.interlock import compute_interlock_polygons
from xyzrender.mo import mo_lobe_svg_items
from xyzrender.skeletal import skeletal_atom_svg, skeletal_bond_svg
from xyzrender.types import ATOM_APPEARANCE, BOND_APPEARANCE, BondAppearance, BondStyle, RenderConfig, ScalarLegend
from xyzrender.utils import project_point, ring_side

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xyzrender.types import VectorArrow
    from xyzrender.utils import RigidTransform

logger = logging.getLogger(__name__)

_HULL_EDGE_DARKEN = 0.4  # mild darken of hull edge stroke vs fill color


REFERENCE_SPAN = 6.0
REFERENCE_CANVAS = 800


@dataclass(frozen=True)
class DrawingScene:
    """Finished drawing geometry, config and legend owned by a paint task."""

    graph: nx.Graph
    config: RenderConfig
    legend: ScalarLegend | None


def drawing_scene(graph: nx.Graph, config: RenderConfig, legend: ScalarLegend | None) -> DrawingScene:
    """Consume finished geometry/style as an owned graph for fitting and paint.

    Every node, edge and ID survives, with nodes ordered by integer ID so all
    drawing and motion arrays share those rows. Scientific attributes have
    already done their work: drawing needs only geometry, concrete appearance,
    image flags and aromatic rings. Arbitrary metadata stays on the source model.
    """
    if set(graph) != set(range(len(graph))) or any(
        not isinstance(node, (int, np.integer)) or isinstance(node, (bool, np.bool_)) for node in graph
    ):
        raise ValueError("Drawing graphs require contiguous integer atom IDs 0..n-1; select or relabel the input.")
    source = graph
    graph = nx.Graph(aromatic_rings=source.graph["aromatic_rings"])
    graph.add_nodes_from(
        (
            node,
            {
                "symbol": data["symbol"],
                "position": data["position"],
                ATOM_APPEARANCE: data[ATOM_APPEARANCE],
                "image": bool(data.get("image")),
            },
        )
        for node, data in sorted(source.nodes(data=True))
    )
    graph.add_edges_from(
        (first, second, {BOND_APPEARANCE: data[BOND_APPEARANCE]}) for first, second, data in source.edges(data=True)
    )
    return DrawingScene(graph, config, legend)


def apply_frame_pose(scene: DrawingScene, pose: RigidTransform, *, positions: np.ndarray | None = None) -> None:
    """Move owned drawing positions, cell and companions through one known pose."""
    pose.apply_positions(scene.graph, positions=positions)
    if scene.config.cell_data is not None:
        pose.apply_cell(scene.config.cell_data)
    apply_companion_pose(scene.config, pose)


def vector_segment(arrow: VectorArrow, global_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Resolve the same physical tail/tip pair for fitting and painting."""
    scale = 1.0 if arrow.is_axis else global_scale
    direction = np.asarray(arrow.vector, dtype=float) * arrow.scale * scale
    origin = np.asarray(arrow.origin, dtype=float)
    tail = origin - direction / 2 if arrow.anchor == "center" else origin
    return tail, tail + direction


def _point_bounds(points, padding, axis, pivot) -> tuple[np.ndarray, np.ndarray]:
    """Bound points or their complete axis orbits, with screen-space padding."""
    if axis is None:
        centers = points[:, :2]
        radii = padding
    else:
        relative = points - pivot
        along = relative @ axis
        perpendicular = np.linalg.norm(relative - np.outer(along, axis), axis=1)
        centers = pivot[:2] + np.outer(along, axis[:2])
        radii = np.outer(perpendicular, np.sqrt(np.maximum(0.0, 1.0 - axis[:2] ** 2))) + padding
    return (centers - radii).min(axis=0), (centers + radii).max(axis=0)


def _drawing_bonds(scene: DrawingScene) -> tuple[list[tuple[int, int, BondAppearance]], set[int]]:
    """Select visible-width edges and their solid endpoints before depth filtering."""
    bonds = []
    solid_nodes: set[int] = set()
    if not scene.config.hide_bonds:
        for first, second, edge in scene.graph.edges(data=True):
            appearance = edge[BOND_APPEARANCE]
            if appearance.width > 0 or appearance.outline_width > 0:
                bonds.append((min(first, second), max(first, second), appearance))
                if appearance.style == BondStyle.SOLID:
                    solid_nodes.update((first, second))
    return bonds, solid_nodes


def _atom_glyph(
    data, cfg: RenderConfig, ref_scale: float, *, has_solid_bond: bool, interlocked: bool = False
) -> tuple[float, float, str, bool]:
    """Resolve a round glyph without changing its physical bond/host radius.

    Radius is in model units; stroke width stays in reference pixels. Bounds
    include the possible marker even when an interlock polygon may suppress it.
    """
    atom = data[ATOM_APPEARANCE]
    radius, stroke_width, stroke_color = atom.radius, atom.stroke_width, atom.stroke_color
    gradient = bool(atom.style.gradient) and not atom.style.skeletal_style
    marker_radius = cfg.bond_width * 0.6 / ref_scale
    if (
        radius < marker_radius
        and cfg.bond_width > 0
        and not atom.hidden
        and not atom.style.skeletal_style
        and not data.get("image", False)
        and data["symbol"] != "*"
        and not has_solid_bond
        and not interlocked
    ):
        radius = marker_radius
        if stroke_width < cfg.bond_outline_width:
            stroke_width, stroke_color = cfg.bond_outline_width, cfg.bond_outline_color
        gradient = gradient or cfg.bond_gradient
    return radius, stroke_width, stroke_color, gradient


def scene_bounds(
    scene: DrawingScene,
    *,
    rotation_axis: np.ndarray | None = None,
    rotation_center: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read the footprint of a bound scene, optionally sweeping a full orbit.

    The producer supplies the physical motion pivot. Labels retain fixed XY
    padding as their anchor moves; they do not rotate as physical rectangles.
    Projected surface extents already use the scene's actual view.

    Hidden atoms participate. The largest bound atom footprint or bond width
    supplies conservative padding for all atoms, including full-orbit fits.
    This is a geometry footprint, not a universal text/glow ink measurement.
    """
    cfg = scene.config
    graph = scene.graph
    positions = np.array([data["position"] for _, data in graph.nodes(data=True)], dtype=float)
    atoms = [data[ATOM_APPEARANCE] for _, data in graph.nodes(data=True)]
    ref_scale = (REFERENCE_CANVAS - 2 * cfg.padding) / REFERENCE_SPAN
    bonds, solid_nodes = _drawing_bonds(scene)
    glyphs = (
        _atom_glyph(data, cfg, ref_scale, has_solid_bond=node in solid_nodes) for node, data in graph.nodes(data=True)
    )
    atom_pad = max(radius + stroke / (2 * ref_scale) for radius, stroke, _, _ in glyphs)
    atom_pad = max(
        atom_pad,
        max((atom.vdw_radius + atom.vdw_stroke_width / (2 * ref_scale) for atom in atoms if atom.vdw), default=0.0),
    )
    for _, _, bond in bonds:
        half_width = bond.width / 2
        if bond.style == BondStyle.DASHED:
            half_width *= max(1.0, bond.config.ts_width)
        elif bond.style == BondStyle.DOTTED:
            half_width *= max(1.0, bond.config.nci_width)
        else:
            if 1.3 < bond.order < 1.7:
                outer = 2 if bond.config.skeletal_style else 1
            else:
                outer = max(1, round(bond.order)) - 1
            half_width += outer * abs(bond.config.bond_gap) * bond.width
        atom_pad = max(atom_pad, (half_width + bond.outline_width) / ref_scale)
    axis = None if rotation_axis is None else np.asarray(rotation_axis) / np.linalg.norm(rotation_axis)
    pivot = None if rotation_center is None else np.asarray(rotation_center)
    groups: list[tuple[np.ndarray, float | np.ndarray]] = [(positions, atom_pad)]
    if cfg.cell_data is not None and cfg.show_cell:
        a, b, c = cfg.cell_data.lattice
        origin = cfg.cell_data.cell_origin
        corners = np.array([origin + i * a + j * b + k * c for i, j, k in product((0, 1), repeat=3)])
        groups.append((corners, 0.0))
    for arrow in cfg.vectors:
        tail, tip = vector_segment(arrow, cfg.vector_scale)
        groups.append((np.array([tail, tip]), 0.0))
        if arrow.label:
            padding = np.array(
                [
                    len(arrow.label) * cfg.label_font_size * 1.2 * 0.35 / ref_scale,
                    cfg.label_font_size * 1.2 / ref_scale,
                ]
            )
            groups.append((tip[None, :], padding))
    bounds = [_point_bounds(points, padding, axis, pivot) for points, padding in groups]

    # Static surface precedence is retained; frame contours are prepared once
    # before fitting, independently of the molecular full-orbit envelope.
    surface_bounds = None
    contour = cfg.dens_contours if cfg.dens_contours is not None else cfg.nci_contours
    if cfg.mo_contours is not None:
        mo = cfg.mo_contours
        if mo.lobe_x_min is not None:
            surface_bounds = np.array([mo.lobe_x_min, mo.lobe_y_min]), np.array([mo.lobe_x_max, mo.lobe_y_max])
    elif contour is not None:
        surface_bounds = np.array([contour.x_min, contour.y_min]), np.array([contour.x_max, contour.y_max])
    if cfg.esp_surface is not None:
        esp = cfg.esp_surface
        surface_bounds = np.array([esp.x_min, esp.y_min]), np.array([esp.x_max, esp.y_max])
    if surface_bounds is not None:
        bounds.append(surface_bounds)
    return np.array([lo for lo, _ in bounds]).min(axis=0), np.array([hi for _, hi in bounds]).max(axis=0)


def fit_scene(scene: DrawingScene) -> tuple[float, float, float, int, int]:
    """Project a ready fixed viewport or compute the requested static crop."""
    cfg = scene.config
    if cfg.fixed_span is not None and cfg.fixed_center is not None:
        scale = (cfg.canvas_size - 2 * cfg.padding) / cfg.fixed_span
        return scale, *cfg.fixed_center, cfg.canvas_size, cfg.canvas_size
    lo, hi = scene_bounds(scene)
    spans = hi - lo
    span = cfg.fixed_span if cfg.fixed_span is not None else max(spans.max(), 1e-6)
    scale = (cfg.canvas_size - 2 * cfg.padding) / span
    if cfg.fixed_span is not None:
        width = height = cfg.canvas_size
    else:
        # Normalize first so the longest extent reaches the requested canvas
        # exactly; multiplying by scale first can lose one pixel to roundoff.
        pixels = spans / span * (cfg.canvas_size - 2 * cfg.padding) + 2 * cfg.padding
        width, height = int(pixels[0]), int(pixels[1])
    center = cfg.fixed_center if cfg.fixed_center is not None else (lo + hi) / 2
    return scale, center[0], center[1], width, height


def animation_viewport(
    bounds: Sequence[tuple[np.ndarray, np.ndarray]],
    center: tuple[float, float],
    *,
    extra_bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[float, tuple[float, float]]:
    """Fit complete frame footprints around the mode's declared fixed center."""
    measured = [*bounds, extra_bounds] if extra_bounds is not None else bounds
    corners = np.array(measured)
    half_span = float(np.abs(corners - np.asarray(center)).max())
    return 2 * max(half_span, 1e-6), center


def _hull_edge_stroke(fill_hex: str) -> str:
    """Return a slightly darkened hex stroke for a hull fill color."""
    return Color.from_hex(fill_hex).darken(strength=_HULL_EDGE_DARKEN).hex


def _sphere_gradient_stops(
    color: Color,
    cfg: RenderConfig,
    strength: float,
    *,
    vdw: bool = False,
    user_space: bool = False,
    fog_color: Color | None = None,
    fog_factor: float = 0.0,
) -> str:
    """Serialize sphere shading stops with optional fog."""
    end = "1" if user_space else "100%"
    if cfg.gradient == "bands":
        bands = cfg.gradient_bands
        palette = get_band_colors(color, cfg, strength)
        stops = [("0%", palette[0])]
        for index in range(bands - 1):
            offset = f"{(index + 1) / bands:.9g}"
            stops.extend(((offset, palette[index]), (offset, palette[index + 1])))
        stops.append((end, palette[-1]))
    elif vdw:
        lo = color.darken(
            strength=strength,
            hue_shift_factor=cfg.hue_shift_factor,
            light_shift_factor=cfg.light_shift_factor,
            saturation_shift_factor=cfg.saturation_shift_factor,
        )
        stops = [("0%", color), (end, lo)]
    else:
        hi, me, lo = get_gradient_colors(color, cfg, strength=strength)
        stops = [("0%", hi), (".4" if user_space else "40%", me), (end, lo)]
    xml = []
    for offset, shade in stops:
        hex_color = blend_fog(shade.hex, fog_color, fog_factor) if fog_color is not None else shade.hex
        xml.append(f'<stop offset="{offset}" stop-color="{hex_color}"/>')
    return "".join(xml)


def _sphere_gradient_def(
    gid: str,
    stops: str,
    *,
    sphere: tuple[float, float, float] | None = None,
    banded: bool = False,
) -> str:
    """Define a shared circle gradient or a smooth fill anchored to a sphere."""
    if sphere is None:
        geometry = 'cx=".5" cy=".5" fx=".35" fy=".35" r=".5"' if banded else 'cx=".5" cy=".5" fx=".33" fy=".33" r=".66"'
        return f'<radialGradient id="{gid}" {geometry}>{stops}</radialGradient>'
    xi, yi, radius = sphere
    geometry = (
        f'cx="{round(xi)}" cy="{round(yi)}" r="{round(radius * 1.32)}" '
        f'fx="{round(xi - radius * 0.34)}" fy="{round(yi - radius * 0.34)}"'
    )
    return f'<defs><radialGradient id="{gid}" gradientUnits="userSpaceOnUse" {geometry}>{stops}</radialGradient></defs>'


def _banded_polygon_svg(
    points: np.ndarray,
    radius: float,
    palette: list[Color],
    *,
    stroke_attr: str = "",
    group_attr: str = "",
    fog_color: Color | None = None,
    fog_factor: float = 0.0,
) -> str:
    """Shade a convex interlock boundary with nested rounded bands."""
    controls = points
    if len(points) > 12:
        closed = np.vstack((points, points[:1]))
        boundary_edges = np.diff(closed, axis=0)
        lengths = np.linalg.norm(boundary_edges, axis=1)
        perimeter = np.r_[0, np.cumsum(lengths)]
        # Sample from a centroid ray so a change of first hull vertex cannot
        # shift the phase of the rounded contours during rotation.
        local_boundary = points - points[0]
        following_boundary = closed[1:] - points[0]
        cross_boundary = (
            local_boundary[:, 0] * following_boundary[:, 1] - local_boundary[:, 1] * following_boundary[:, 0]
        )
        boundary_denom = 3 * cross_boundary.sum()
        if abs(boundary_denom) > 1e-12 and perimeter[-1] > 1e-12:
            centroid = points[0] + ((local_boundary + following_boundary) * cross_boundary[:, None]).sum(axis=0) / (
                boundary_denom
            )
            fraction = np.divide(
                centroid[1] - points[:, 1],
                boundary_edges[:, 1],
                out=np.zeros(len(points)),
                where=boundary_edges[:, 1] != 0,
            )
            crossing = (boundary_edges[:, 1] != 0) & (fraction >= 0) & (fraction <= 1)
            x = points[:, 0] + fraction * boundary_edges[:, 0]
            edge = int(np.argmin(np.where(crossing, x, np.inf)))
            origin = perimeter[edge] + fraction[edge] * lengths[edge]
            samples = (origin + np.linspace(0, perimeter[-1], 12, endpoint=False)) % perimeter[-1]
            controls = np.column_stack([np.interp(samples, perimeter, closed[:, axis]) for axis in (0, 1)])
    # Work relative to one vertex to avoid cancellation in the area centroid.
    midpoints = (controls + np.roll(controls, -1, axis=0)) / 2
    local = midpoints - midpoints[0]
    following = np.roll(local, -1, axis=0)
    cross = local[:, 0] * following[:, 1] - local[:, 1] * following[:, 0]
    area = cross.sum()
    if abs(area) <= 1e-12:
        anchor = midpoints.mean(axis=0)
    else:
        center = ((local + following) * cross[:, None]).sum(axis=0) / (3 * area)
        direction = np.array([-0.30 * radius, -0.30 * radius])
        edges = following - local
        distances = np.sign(area) * (edges[:, 0] * (center[1] - local[:, 1]) - edges[:, 1] * (center[0] - local[:, 0]))
        rates = np.sign(area) * (edges[:, 0] * direction[1] - edges[:, 1] * direction[0])
        limits = np.divide(distances, -rates, out=np.full_like(rates, np.inf), where=rates < 0)
        # Retain the usual offset unless it gets too close to a fragment's edge.
        anchor = midpoints[0] + center + direction * min(1.0, 0.8 * float(limits.min()))
    svg = [f"<g{group_attr}>"]
    outer_coords = " ".join(f"{x:.3f},{y:.3f}" for x, y in points)
    for index, shade in enumerate(reversed(palette)):
        fraction = (len(palette) - index) / len(palette)
        fill = blend_fog(shade.hex, fog_color, fog_factor) if fog_color is not None else shade.hex
        if index == 0:
            svg.append(f'<polygon points="{outer_coords}" fill="{fill}"/>')
        else:
            band = anchor + fraction * (midpoints - anchor)
            control = anchor + fraction * (controls[0] - anchor)
            # At each midpoint, SVG's reflected T control is the next vertex.
            path = f"M{band[-1, 0]:.3f},{band[-1, 1]:.3f} Q{control[0]:.3f},{control[1]:.3f} "
            path += f"{band[0, 0]:.3f},{band[0, 1]:.3f} "
            path += " ".join(f"T{x:.3f},{y:.3f}" for x, y in band[1:])
            svg.append(f'<path d="{path} Z" fill="{fill}"/>')
    if stroke_attr:
        # Stroke last: narrow fragments must not let inner bands cover it.
        svg.append(f'<polygon points="{outer_coords}" fill="none"{stroke_attr}/>')
    svg.append("</g>")
    return "".join(svg)


def render_svg(graph, config: RenderConfig | None = None, *, _log: bool = True, _unique_ids: bool = True) -> str:
    """Own a raw graph/config and admit its requested view before painting."""
    from xyzrender.align import prepare_view
    from xyzrender.config import build_render_config
    from xyzrender.types import Molecule

    cfg = config or RenderConfig()
    validate_cmap_selection(atom=cfg.atom_cmap is not None, bond=cfg.bond_cmap is not None)
    owned = build_render_config(cfg, {})
    model = Molecule(graph=copy.deepcopy(graph), cell_data=owned.cell_data)
    capture_hydrogen_visibility(model.graph, owned)
    prepare_view(model, owned)
    legend = bind_appearance(model.graph, owned)
    return _paint_svg(drawing_scene(model.graph, owned, legend), _log=_log, _unique_ids=_unique_ids)


def _paint_svg(scene: DrawingScene, *, _log: bool = True, _unique_ids: bool = True) -> str:
    """Project and paint a scene already in its resolved view.

    Producers pass the terminal drawing graph: geometry, bound atom/bond
    records, image flags and aromatic rings. Scientific metadata belongs to
    preparation. This consumer never chooses an orientation.
    """
    graph = scene.graph
    cfg = scene.config
    scale, cx, cy, canvas_w, canvas_h = fit_scene(scene)
    node_ids = list(graph)
    n = len(node_ids)
    symbols = [graph.nodes[i]["symbol"] for i in node_ids]
    pos = np.array([graph.nodes[i]["position"] for i in node_ids], dtype=float)

    atoms = [graph.nodes[node][ATOM_APPEARANCE] for node in node_ids]
    atom_styles = [atom.style for atom in atoms]

    # Read vector origins/directions already in the resolved view
    _vec_origins = np.array([va.origin for va in cfg.vectors], dtype=float) if cfg.vectors else np.full((0, 3), np.nan)

    raw_vdw = np.array([atom.raw_vdw for atom in atoms])
    radii = np.array([atom.radius for atom in atoms])
    vdw_radii = np.array([atom.vdw_radius for atom in atoms])
    vdw_set = {i for i, atom in enumerate(atoms) if atom.vdw}
    ref_scale = (REFERENCE_CANVAS - 2 * cfg.padding) / REFERENCE_SPAN

    # scale_ratio: encodes both molecule complexity AND canvas size so that
    # bond/label widths defined at REFERENCE_CANVAS grow proportionally on larger canvases.
    scale_ratio = scale / ref_scale
    bw = cfg.bond_width * scale_ratio
    fs_label = cfg.label_font_size * scale_ratio
    # Mesh/wire surface stroke widths (scaled with canvas like bond widths)
    _mesh_sw = max(2.0, 6.0 * scale_ratio)
    _mesh_inner_sw = max(1.5, 3.5 * scale_ratio)

    if _log:
        logger.debug(
            "Render: %d atoms, %d bonds, scale=%.2f, center=(%.2f, %.2f)", n, graph.number_of_edges(), scale, cx, cy
        )
    z_order = np.argsort(pos[:, 2])
    _z_rank = np.empty(n, dtype=int)  # atom_idx → position in z_order
    _z_rank[z_order] = np.arange(n)

    # Pre-project all atom positions to 2D (vectorized)
    _px = canvas_w / 2 + scale * (pos[:, 0] - cx)  # (n,) projected x
    _py = canvas_h / 2 - scale * (pos[:, 1] - cy)  # (n,) projected y

    # Pre-extract per-atom flags to avoid repeated NetworkX lookups in the render loop
    _is_image = [graph.nodes[nid].get("image", False) for nid in node_ids]
    colors = [atom.color for atom in atoms]
    _color_hex = [color.hex for color in colors]
    _bond_endpoint_hex = [atom.endpoint_hex for atom in atoms]
    legend = scene.legend

    cbar_vmin: float | None = None
    cbar_vmax: float | None = None
    cbar_palette: str | None = None
    if cfg.cbar and legend is not None:
        cbar_vmin, cbar_vmax = legend.vmin, legend.vmax
        cbar_palette = legend.palette
    elif cfg.cbar and cfg.esp_surface is not None:
        cbar_vmin = cfg.esp_surface.esp_vmin
        cbar_vmax = cfg.esp_surface.esp_vmax
        cbar_palette = cfg.cmap_palette or DEFAULT_ESP_PALETTE

    # Reserve space on the right for the cmap colorbar.
    # canvas_w stays at the molecule width so project_point() keeps the molecule centred there.
    # _cb_svg_w is the full SVG width used only in the viewBox / width attribute.
    cb_extra_w = (
        colorbar_extra_width(cbar_vmin, cbar_vmax, fs_label, cfg.cbar_unit)
        if cbar_vmin is not None and cbar_vmax is not None
        else 0
    )
    _cb_svg_w = canvas_w + cb_extra_w

    bonds, _has_solid_bond = _drawing_bonds(scene)

    hidden = {i for i, atom in enumerate(atoms) if atom.hidden}
    aromatic_rings = [] if cfg.hide_bonds else graph.graph["aromatic_rings"]

    # Normalized depth, with a dead-zone near the front. Shared by fog and depth-of-field.
    zr = max(pos[:, 2].max() - pos[:, 2].min(), 1e-6)
    fog_d = np.clip((pos[:, 2].max() - pos[:, 2] - _FOG_NEAR) / zr, 0.0, 1.0)

    # One alpha per depth, for every primitive: fogging bonds less than the atoms they
    # join makes them read as nearer.
    fog_f = fog_alpha(fog_d, cfg.fog_strength) if cfg.fog else np.zeros(n)
    fog_col = fog_target(cfg.background, cfg.fog_color)

    # Depth-of-field: per-atom blur bucket (0 = sharp front, N-1 = max blur back)
    n_dof_levels = 20
    dof_buckets: list[int] = []
    if cfg.dof:
        dof_buckets = [int(d * (n_dof_levels - 1) + 0.5) for d in fog_d]
    glow_indices = {i for i, atom in enumerate(atoms) if atom.glow}
    glow_strength = cfg.glow_strength

    # --- Build SVG ---
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'viewBox="0 0 {_cb_svg_w} {canvas_h}" width="{_cb_svg_w}" height="{canvas_h}"'
        + (' style="background:transparent"' if cfg.transparent else "")
        + ">"
    ]
    if not cfg.transparent:
        svg.append(f'  <rect width="100%" height="100%" fill="{cfg.background}"/>')

    # DoF filter definitions
    if cfg.dof:
        svg.append("  <defs>")
        for lvl in range(n_dof_levels):
            blur = lvl / max(n_dof_levels - 1, 1) * cfg.dof_strength
            svg.append(
                f'    <filter id="dof{lvl}" x="-50%" y="-50%" width="200%" height="200%">'
                f'<feGaussianBlur stdDeviation="{blur:.2f}"/></filter>'
            )
        svg.append("  </defs>")
    if glow_indices:
        svg.append("  <defs>")
        svg.append(
            f'    <filter id="glow" x="-100%" y="-100%" width="300%" height="300%">'
            f'<feGaussianBlur stdDeviation="{glow_strength:.2f}"/></filter>'
        )
        svg.append("  </defs>")

    # Cache definitions only when a circle requests its fill. Interlock
    # polygons use their own position-anchored gradients below.
    atom_material_ids: dict[tuple, str] = {}
    atom_material_defs: list[str] = []
    _atom_defs_index = len(svg)

    # --- Convex hull facets (low-alpha plane behind molecule) ---
    if cfg.show_convex_hull:
        palette = [resolve_color(c) for c in cfg.hull_colors]
        hull_color_hex = palette[0]
        per_color: list[str] | None = None

        _raw_idx = cfg.hull_atom_indices
        subsets = normalize_hull_subsets(_raw_idx) if _raw_idx is not None else None

        if subsets:
            all_facets: list[tuple[np.ndarray, float]] = []
            subset_indices: list[int] = []
            for idx, subset in enumerate(subsets):
                if cfg.hull_ordered:
                    valid = [i for i in subset if 0 <= i < n]
                    sub_facets = get_ring_facets(pos, valid)
                else:
                    include_mask = np.zeros(n, dtype=bool)
                    for i in subset:
                        if 0 <= i < n:
                            include_mask[i] = True
                    sub_facets = get_silhouette_polygon(pos, include_mask)
                all_facets.extend(sub_facets)
                subset_indices.extend([idx] * len(sub_facets))
            facets = all_facets
            # Per-subset colors (cycling palette)
            if subset_indices:
                with_idx = list(zip(all_facets, subset_indices, strict=True))
                with_idx.sort(key=lambda x: x[0][1])
                sorted_facets = [f for f, _ in with_idx]
                indices_sorted = [si for _, si in with_idx]
                per_color = [palette[i % len(palette)] for i in indices_sorted]
                facets = sorted_facets
        elif subsets is None:
            # No indices specified — use all heavy (non-H, non-dummy) atoms
            include_mask = np.array([s not in ("*", "H") for s in symbols]) if n > 0 else None
            facets = get_silhouette_polygon(pos, include_mask)
        else:
            # Empty indices list — no hull
            facets = []

        if facets:
            svg.extend(
                hull_facets_svg(
                    facets,
                    hull_color_hex,
                    cfg.hull_opacity,
                    scale,
                    cx,
                    cy,
                    canvas_w,
                    canvas_h,
                    per_facet_color_hex=per_color,
                )
            )

        # Non-bond hull edges (1-skeleton) — darkened shade of the hull fill
        if cfg.show_hull_edges:
            bond_pairs = {(i, j) for i, j, _ in bonds}
            # Each entry: ((ni, nj), mid_z, edge_color)
            hull_edges_with_z: list[tuple[tuple[int, int], float, str]] = []
            if subsets:
                for sidx, subset in enumerate(subsets):
                    sub_color = _hull_edge_stroke(palette[sidx % len(palette)])
                    if cfg.hull_ordered:
                        valid = [i for i in subset if 0 <= i < n]
                        edges = get_ring_edges(valid)
                    else:
                        include_mask = np.zeros(n, dtype=bool)
                        for i in subset:
                            if 0 <= i < n:
                                include_mask[i] = True
                        edges = get_convex_hull_edges_silhouette(pos, include_mask)
                    for ni, nj in edges:
                        if (ni, nj) not in bond_pairs:
                            mid_z = (pos[ni][2] + pos[nj][2]) / 2.0
                            hull_edges_with_z.append(((ni, nj), mid_z, sub_color))
            elif subsets is None:
                include_mask = np.array([s not in ("*", "H") for s in symbols]) if n > 0 else None
                edge_hex = _hull_edge_stroke(hull_color_hex)
                for ni, nj in get_convex_hull_edges_silhouette(pos, include_mask):
                    if (ni, nj) not in bond_pairs:
                        mid_z = (pos[ni][2] + pos[nj][2]) / 2.0
                        hull_edges_with_z.append(((ni, nj), mid_z, edge_hex))
            hull_edges_with_z.sort(key=lambda x: x[1])
            hull_lw = max(bw * cfg.hull_edge_width_ratio, 1.0)
            for (ni, nj), _, edge_color in hull_edges_with_z:
                x1, y1 = project_point(pos[ni], scale, cx, cy, canvas_w, canvas_h)
                x2, y2 = project_point(pos[nj], scale, cx, cy, canvas_w, canvas_h)
                svg.append(
                    f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                    f'stroke="{edge_color}" stroke-width="{hull_lw:.1f}" stroke-linecap="round" '
                    f'stroke-opacity="{cfg.hull_opacity:.3f}"/>'
                )

    # --- Vector arrows: prepare for z-interleaved drawing ---
    # Vectors are drawn just before the atom at their depth in the back-to-front
    # loop below, so each shaft is covered by its own atom while still being
    # occluded by any atoms closer to the viewer.
    # Heads protruding in front of their host are redrawn after the atoms.
    _vec_lw = max(bw * 0.6, 1.5) if cfg.vectors else 0.0
    _fs_vec = fs_label * 1.2 if cfg.vectors else 0.0
    # Back-to-front order (ascending z, matching z_order convention)
    _pending_vecs = sorted(range(len(cfg.vectors)), key=lambda vi: _vec_origins[vi][2]) if cfg.vectors else []
    _pv_pos = 0  # pointer into _pending_vecs
    _vec_depth_tolerance = 0.0

    # Test each head against its host's already-bound physical radius.
    _vec_tip3d: list = []
    _vec_tail3d: list = []
    _vec_head_front: list[bool] = []
    if cfg.vectors:
        # Atom batches and arrow points can round differently under one pose.
        # Resolve numerical depth ties here; fixed arrow origins remain fixed.
        _vec_depth_tolerance = (
            32 * np.finfo(float).eps * max(np.abs(pos).max(initial=1.0), np.abs(_vec_origins).max(initial=1.0))
        )
        for vi in range(len(cfg.vectors)):
            va = cfg.vectors[vi]
            tail3d, tip3d = vector_segment(va, cfg.vector_scale)
            _vec_tip3d.append(tip3d)
            _vec_tail3d.append(tail3d)
            # Resolve host atom: use the prescribed index when available (atom-index
            # origin from JSON), otherwise fall back to a nearest-neighbour search.
            if va.host_atom is not None:
                host_ai = va.host_atom
            else:
                host_ai = int(np.argmin(np.linalg.norm(pos - _vec_origins[vi], axis=1)))
            host_z = pos[host_ai][2]
            host_r = radii[host_ai]
            # Tip protrudes in front when tip_z > host_z + host_r
            _vec_head_front.append(bool(tip3d[2] > host_z + host_r))

    # --- Unit cell box (12 edges, drawn before atoms so bonds/atoms render on top) ---
    if cfg.cell_data is not None and cfg.show_cell:
        lat = cfg.cell_data.lattice
        a_vec, b_vec, c_vec = lat[0], lat[1], lat[2]
        orig3d = cfg.cell_data.cell_origin
        # 8 vertices indexed by (i,j,k)
        verts: dict[tuple[int, int, int], tuple[float, float]] = {}
        for i, j, k in itertools.product((0, 1), repeat=3):
            p3d = orig3d + i * a_vec + j * b_vec + k * c_vec
            verts[(i, j, k)] = project_point(p3d, scale, cx, cy, canvas_w, canvas_h)
        # 12 edges: 4 along each axis direction
        cell_lw = cfg.cell_line_width * scale_ratio
        cell_dash = f"{cell_lw * 2.5:.1f},{cell_lw * 3.0:.1f}"
        svg.append("  <!-- cell box -->")
        # Edges along a (vary i, fix j,k)
        for j, k in itertools.product((0, 1), repeat=2):
            x1, y1 = verts[(0, j, k)]
            x2, y2 = verts[(1, j, k)]
            svg.append(
                f'  <line class="cell-edge" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="{cfg.cell_color}" stroke-width="{cell_lw:.1f}" '
                f'stroke-dasharray="{cell_dash}" stroke-linecap="round"/>'
            )
        # Edges along b (vary j, fix i,k)
        for i, k in itertools.product((0, 1), repeat=2):
            x1, y1 = verts[(i, 0, k)]
            x2, y2 = verts[(i, 1, k)]
            svg.append(
                f'  <line class="cell-edge" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="{cfg.cell_color}" stroke-width="{cell_lw:.1f}" '
                f'stroke-dasharray="{cell_dash}" stroke-linecap="round"/>'
            )
        # Edges along c (vary k, fix i,j)
        for i, j in itertools.product((0, 1), repeat=2):
            x1, y1 = verts[(i, j, 0)]
            x2, y2 = verts[(i, j, 1)]
            svg.append(
                f'  <line class="cell-edge" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="{cfg.cell_color}" stroke-width="{cell_lw:.1f}" '
                f'stroke-dasharray="{cell_dash}" stroke-linecap="round"/>'
            )

    # Surface overlays (NCI patches, pore spheres, MO lobes) share one z-sorted
    # queue so each item interleaves with atoms at its own depth.  Drained
    # back-to-front in the atom loop.
    _overlays: list[tuple[float, list[str]]] = []
    _overlay_idx = 0

    if cfg.nci_contours is not None:
        from xyzrender.nci import nci_lobe_svg_items, nci_static_svg_defs

        if cfg.nci_contours.raster_png:
            svg.extend(nci_static_svg_defs(cfg.nci_contours, scale, cx, cy, canvas_w, canvas_h))
        _overlays.extend(
            nci_lobe_svg_items(
                cfg.nci_contours,
                cfg.surface_opacity,
                scale,
                cx,
                cy,
                canvas_w,
                canvas_h,
                surface_style=cfg.surface_style,
                stroke_width=_mesh_sw,
                mesh_inner_width=_mesh_inner_sw,
            )
        )

    # --- Pore volume spheres (z-interleaved) ---
    # Uses cfg.pore_node_ids: list of node-ID lists per pore.
    # Centroid + radius computed from oriented positions (post-PCA).
    if cfg.pore_spheres and cfg.pore_node_ids:
        from xyzrender.hull import pore_size_colors

        fp_colors = pore_size_colors(cfg.pore_node_ids, graph)
        # Use fingerprint colours only when multiple distinct pore types exist.
        # Otherwise use the configured pore sphere colour.
        if len(set(fp_colors)) > 1:
            pore_colors = fp_colors
        else:
            pore_colors = [cfg.pore_sphere_color] * len(cfg.pore_node_ids)
        _pore_grad_cache: dict[str, str] = {}
        svg.append("  <defs>")
        for hex_color in set(pore_colors):
            base = Color.from_hex(hex_color)
            dark = base.darken(
                strength=cfg.vdw_gradient_strength,
                hue_shift_factor=cfg.hue_shift_factor,
                light_shift_factor=cfg.light_shift_factor,
                saturation_shift_factor=cfg.saturation_shift_factor,
            )
            gid = f"pore_{hex_color[1:]}"
            _pore_grad_cache[hex_color] = gid
            svg.append(
                f'    <radialGradient id="{gid}" cx=".5" cy=".5" fx=".33" fy=".33" r=".66">'
                f'<stop offset="0%" stop-color="{base.hex}"/>'
                f'<stop offset="100%" stop-color="{dark.hex}"/>'
                f"</radialGradient>"
            )
        svg.append("  </defs>")
        for pidx, node_ids in enumerate(cfg.pore_node_ids):
            # Use true centroids/radii when available (accurate coarse-grain positions).
            # Fall back to node-mean for backwards compatibility.
            if cfg.pore_centroids and cfg.pore_radii and pidx < len(cfg.pore_centroids):
                centroid = np.array(cfg.pore_centroids[pidx])
                radius = cfg.pore_radii[pidx]
            else:
                valid = [i for i in node_ids if 0 <= i < n]
                if len(valid) < 3:
                    continue
                ring_pos = pos[valid]
                centroid = ring_pos.mean(axis=0)
                dists = np.linalg.norm(ring_pos - centroid, axis=1)
                radius = float(dists.min()) * 0.7
            sx, sy = project_point(centroid, scale, cx, cy, canvas_w, canvas_h)
            sr = radius * scale
            z_depth = float(centroid[2])
            gid = _pore_grad_cache[pore_colors[pidx]]
            sphere_svg = [
                f'  <circle cx="{sx:.1f}" cy="{sy:.1f}" r="{sr:.1f}" '
                f'fill="url(#{gid})" fill-opacity="{cfg.pore_sphere_opacity:.2f}" stroke="none"/>'
            ]
            _overlays.append((z_depth, sphere_svg))

    # --- MO orbital lobes (z-interleaved) ---
    if cfg.mo_contours is not None:
        # Each lobe resolves its queue-z against the atoms it overlaps in 2D
        # (see :func:`_lobe_effective_z`); fog z-range matches the atom loop's.
        _mo_fog_z_front = float(pos[:, 2].max())
        _mo_fog_z_range = float(max(pos[:, 2].max() - pos[:, 2].min(), 1e-6))
        _overlays.extend(
            mo_lobe_svg_items(
                cfg.mo_contours,
                cfg.surface_opacity,
                scale,
                cx,
                cy,
                canvas_w,
                canvas_h,
                surface_style=cfg.surface_style,
                stroke_width=_mesh_sw,
                mesh_inner_width=_mesh_inner_sw,
                flat=cfg.flat_mo,
                outline_width=cfg.mo_outline_width * scale_ratio,
                outline_color=cfg.mo_outline_color,
                atom_pos=pos,
                atom_radii=radii,
                fog_enabled=cfg.fog,
                fog_strength=cfg.fog_strength,
                fog_col=fog_col,
                fog_z_front=_mo_fog_z_front,
                fog_z_range=_mo_fog_z_range,
            )
        )

    # Stable sort preserves insertion order for ties, so internally-z-sorted
    # NCI items stay coherent against MO / pore items at the same depth.
    _overlays.sort(key=lambda x: x[0])

    def _drain_overlays(next_z: float) -> None:
        nonlocal _overlay_idx
        while _overlay_idx < len(_overlays) and _overlays[_overlay_idx][0] < next_z:
            svg.extend(_overlays[_overlay_idx][1])
            _overlay_idx += 1

    # Interleaved z-order: for each atom, render it then its bonds to deeper atoms

    # Cylinder shading: cache gradient colours and counter for unique IDs
    _bs_counter = itertools.count()
    _shade_color_cache: dict[tuple[str, float, float, float, float], tuple[str, str]] = {}
    # Deferred atom layers: draw all edges first, then place nodes on top for a
    # clean diagram-like aesthetic (enabled by atoms_above_bonds).
    _deferred_atom_layers: list[str] = []
    # Bond edge stroke: a wider shadow line behind each bond, collected into a
    # deferred layer inserted at the base of the molecule group.
    _bond_outline_layer: list[str] = []
    _atoms_above = any(style.atoms_above_bonds for style in atom_styles)

    def _shaded_stroke(color_hex, lx1, ly1, lx2, ly2, w, lpx, lpy, shade_cfg):
        """Return an SVG stroke value — flat colour or perpendicular gradient.

        When *shade_cfg* is not None, creates a cylinder-shading gradient using
        ``get_gradient_colors`` (same system as atom radial gradients) and
        returns ``url(#id)``.  Otherwise returns the plain hex colour.
        """
        if shade_cfg is None:
            return color_hex
        key = (
            color_hex,
            shade_cfg.bond_gradient_strength,
            shade_cfg.hue_shift_factor,
            shade_cfg.light_shift_factor,
            shade_cfg.saturation_shift_factor,
        )
        if key not in _shade_color_cache:
            hi, _me, lo = get_gradient_colors(
                Color.from_str(color_hex), shade_cfg, strength=shade_cfg.bond_gradient_strength
            )
            _shade_color_cache[key] = (hi.hex, lo.hex)
        hi_hex, lo_hex = _shade_color_cache[key]
        sid = f"bs{next(_bs_counter)}"
        half = w * 0.5
        mx, my = (lx1 + lx2) / 2, (ly1 + ly2) / 2
        gx1, gy1 = mx - lpx * half, my - lpy * half
        gx2, gy2 = mx + lpx * half, my + lpy * half
        # 3-stop gradient: lo → hi → lo  (symmetric cylinder shading —
        # specular highlight at centre, dark edges)
        svg.append(
            f'  <defs><linearGradient id="{sid}" x1="{gx1:.1f}" y1="{gy1:.1f}" '
            f'x2="{gx2:.1f}" y2="{gy2:.1f}" gradientUnits="userSpaceOnUse">'
            f'<stop offset="0%" stop-color="{lo_hex}"/>'
            f'<stop offset="50%" stop-color="{hi_hex}"/>'
            f'<stop offset="100%" stop-color="{lo_hex}"/>'
            f"</linearGradient></defs>"
        )
        return f"url(#{sid})"

    def _bond_line(lx1, ly1, lx2, ly2, w, color_hex, lpx, lpy, shade_cfg, op_attr, dash=""):
        """Emit a single bond line — flat or cylinder-shaded."""
        stroke = _shaded_stroke(color_hex, lx1, ly1, lx2, ly2, w, lpx, lpy, shade_cfg)
        svg.append(
            f'  <line x1="{lx1:.1f}" y1="{ly1:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
            f'stroke="{stroke}" stroke-width="{w:.1f}" stroke-linecap="round"{dash}{op_attr}/>'
        )

    def _element_line(
        lx1,
        ly1,
        lx2,
        ly2,
        w,
        ci_hex,
        cj_hex,
        ri,
        rj,
        lpx,
        lpy,
        *,
        fog_enabled,
        fi,
        fj,
        shade_cfg,
        op_attr,
        dash="",
    ):
        """Emit a half-bond split line with element colouring.

        *ri*, *rj* are raw VdW radii for radius-weighted midpoint.
        Each half is individually cylinder-shaded when *shade_cfg* is set.
        """
        avg_fog = (fi + fj) / 2
        c1 = blend_fog(ci_hex, fog_col, avg_fog) if fog_enabled else ci_hex
        c2 = blend_fog(cj_hex, fog_col, avg_fog) if fog_enabled else cj_hex
        # Skip split when both endpoints are the same colour (e.g. C-C bonds)
        if c1 == c2:
            _bond_line(lx1, ly1, lx2, ly2, w, c1, lpx, lpy, shade_cfg, op_attr, dash)
        else:
            t = ri / (ri + rj) if (ri + rj) > 0 else 0.5
            # Keep dashed stroke continuity (e.g. aromatic dashed side) by using
            # one line with a hard-stop gradient at the endpoint split ratio.
            if dash:
                sid = f"be{next(_bs_counter)}"
                off = max(0.0, min(100.0, 100.0 * t))
                svg.append(
                    f'  <defs><linearGradient id="{sid}" x1="{lx1:.1f}" y1="{ly1:.1f}" '
                    f'x2="{lx2:.1f}" y2="{ly2:.1f}" gradientUnits="userSpaceOnUse">'
                    f'<stop offset="0%" stop-color="{c1}"/>'
                    f'<stop offset="{off:.4f}%" stop-color="{c1}"/>'
                    f'<stop offset="{off:.4f}%" stop-color="{c2}"/>'
                    f'<stop offset="100%" stop-color="{c2}"/>'
                    f"</linearGradient></defs>"
                )
                svg.append(
                    f'  <line x1="{lx1:.1f}" y1="{ly1:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
                    f'stroke="url(#{sid})" stroke-width="{w:.1f}" stroke-linecap="round"{dash}{op_attr}/>'
                )
            else:
                xm = lx1 + (lx2 - lx1) * t
                ym = ly1 + (ly2 - ly1) * t
                _bond_line(lx1, ly1, xm, ym, w, c1, lpx, lpy, shade_cfg, op_attr, dash)
                _bond_line(xm, ym, lx2, ly2, w, c2, lpx, lpy, shade_cfg, op_attr, dash)

    def _emit_line(
        lx1,
        ly1,
        lx2,
        ly2,
        w,
        color_hex,
        lpx,
        lpy,
        *,
        shade,
        op_attr,
        dash,
        by_element,
        ci_hex,
        cj_hex,
        ri_vdw,
        rj_vdw,
        fi,
        fj,
        stroke_i,
        stroke_j,
        stroke_w,
        phase="both",
    ):
        """Dispatch a single bond line — element-coloured or uniform.

        ``phase``: ``"both"`` → outline to back-layer + fill inline;
        ``"outline"`` or ``"fill"`` → only that part, inline.  Outline is
        a wider round-capped line at the same endpoints as the fill.
        """
        emit_outline = phase != "fill" and stroke_i and stroke_w > 0
        if emit_outline:
            stroke = stroke_i
            if stroke_j and stroke_j != stroke_i:
                sid = f"bo{next(_bs_counter)}"
                svg.append(
                    f'  <defs><linearGradient id="{sid}" x1="{lx1:.1f}" y1="{ly1:.1f}" '
                    f'x2="{lx2:.1f}" y2="{ly2:.1f}" gradientUnits="userSpaceOnUse">'
                    f'<stop offset="0%" stop-color="{stroke_i}"/>'
                    f'<stop offset="100%" stop-color="{stroke_j}"/>'
                    f"</linearGradient></defs>"
                )
                stroke = f"url(#{sid})"
            ow = w + 2 * stroke_w
            line = (
                f'  <line x1="{lx1:.1f}" y1="{ly1:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
                f'stroke="{stroke}" stroke-width="{ow:.1f}" stroke-linecap="round"{dash}{op_attr}/>'
            )
            if phase == "both":
                _bond_outline_layer.append(line)
            else:
                svg.append(line)
        if phase == "outline":
            return
        if by_element:
            _element_line(
                lx1,
                ly1,
                lx2,
                ly2,
                w,
                ci_hex,
                cj_hex,
                ri_vdw,
                rj_vdw,
                lpx,
                lpy,
                fog_enabled=cfg.fog,
                fi=fi,
                fj=fj,
                shade_cfg=shade,
                op_attr=op_attr,
                dash=dash,
            )
        else:
            _bond_line(lx1, ly1, lx2, ly2, w, color_hex, lpx, lpy, shade, op_attr, dash)

    def add_bond(
        ai,
        aj,
        attrs: BondAppearance,
        geometry: tuple[float, float, float, float, float, float] | None,
        *,
        phase: str = "both",
    ):
        """Draw a resolved edge; only projection and glyph geometry happen here."""
        bo, style, opacity = attrs.order, attrs.style, attrs.opacity
        bcfg = attrs.config
        color_override = attrs.color
        _bw = attrs.width * scale_ratio
        _gap = bcfg.bond_gap * _bw
        _bond_color = attrs.color if attrs.color is not None else bcfg.bond_color
        _stroke_color = attrs.outline_color
        _stroke_width = attrs.outline_width * scale_ratio
        _scfg = bcfg if bcfg.bond_gradient else None

        if bcfg.skeletal_style:
            skeletal_bond_svg(
                svg,
                ai,
                aj,
                bo,
                style,
                opacity,
                pos=pos,
                symbols=symbols,
                radii=radii,
                bw=_bw,
                gap=_gap,
                fs_label=fs_label,
                scale=scale,
                cx=cx,
                cy=cy,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                fog_f=fog_f,
                fog_col=fog_col,
                fog_enabled=cfg.fog,
                bond_color=_bond_color,
                color_override=color_override,
                aromatic_rings=aromatic_rings,
            )
            return

        if geometry is None:
            return
        x1, y1, x2, y2, px, py = geometry

        by_element = color_override is None
        ci_hex = cj_hex = color = ""
        if by_element:
            ci_hex = _bond_endpoint_hex[ai]
            cj_hex = _bond_endpoint_hex[aj]
        else:
            color = color_override if color_override is not None else _bond_color
            if cfg.fog:
                color = blend_fog(color, fog_col, (fog_f[ai] + fog_f[aj]) / 2)

        op_attr = f' opacity="{opacity:.2f}"' if opacity < 1.0 else ""

        # Per-bond args shared by every _emit_line call
        _fi = fog_f[ai]
        _fj = fog_f[aj]
        _ri_vdw = raw_vdw[ai]
        _rj_vdw = raw_vdw[aj]
        _si = _stroke_color
        _sj = _stroke_color
        if _stroke_color and cfg.fog:
            _si = blend_fog(_stroke_color, fog_col, _fi)
            _sj = blend_fog(_stroke_color, fog_col, _fj)

        segments = []
        if style == BondStyle.DASHED:
            _dm, _gm = bcfg.ts_dash
            dd, gg = _bw * _dm, _bw * _gm
            dash = f' stroke-dasharray="{dd:.1f},{gg:.1f}"'
            segments.append((x1, y1, x2, y2, _bw * bcfg.ts_width, None, dash))
        elif style == BondStyle.DOTTED:
            _dm, _gm = bcfg.nci_dash
            dd, gg = _bw * _dm, _bw * _gm
            dash = f' stroke-dasharray="{dd:.1f},{gg:.1f}"'
            segments.append((x1, y1, x2, y2, _bw * bcfg.nci_width, None, dash))
        elif 1.3 < bo < 1.7:
            side = ring_side(pos, ai, aj, aromatic_rings, x1, y1, x2, y2, px, py, scale, cx, cy, canvas_w, canvas_h)
            w = _bw * 0.7
            for ib in [-1, 1]:
                ox, oy = px * ib * _gap, py * ib * _gap
                dash = f' stroke-dasharray="{w * 1.0:.1f},{w * 2.0:.1f}"' if ib == side else ""
                segments.append((x1 + ox, y1 + oy, x2 + ox, y2 + oy, w, _scfg if not dash else None, dash))
        else:
            nb = max(1, round(bo))
            w = _bw if nb == 1 else _bw * 0.7
            for ib in range(-nb + 1, nb, 2):
                ox, oy = px * ib * _gap, py * ib * _gap
                segments.append((x1 + ox, y1 + oy, x2 + ox, y2 + oy, w, _scfg, ""))

        for lx1, ly1, lx2, ly2, w, shade, dash in segments:
            _emit_line(
                lx1,
                ly1,
                lx2,
                ly2,
                w,
                color,
                px,
                py,
                shade=shade,
                op_attr=op_attr,
                dash=dash,
                by_element=by_element,
                ci_hex=ci_hex,
                cj_hex=cj_hex,
                ri_vdw=_ri_vdw,
                rj_vdw=_rj_vdw,
                fi=_fi,
                fj=_fj,
                stroke_i=_si,
                stroke_j=_sj,
                stroke_w=_stroke_width,
                phase=phase,
            )

    # Project canonical edge directions once, then schedule each edge at its
    # back atom. Outline and fill consume the same depth-ordered schedule.
    bond_schedule: dict[
        int, list[tuple[int, BondAppearance, tuple[float, float, float, float, float, float] | None, str]]
    ] = {}
    if bonds:
        _bi = np.array([i for i, _, _ in bonds])
        _bj = np.array([j for _, j, _ in bonds])
        # Vectorized 3D geometry
        _rij = pos[_bj] - pos[_bi]  # (nb, 3)
        _dist = np.sqrt((_rij * _rij).sum(axis=1))  # (nb,)
        _valid = _dist > 1e-6
        _d = np.zeros_like(_rij)
        _d[_valid] = _rij[_valid] / _dist[_valid, None]
        _ri = radii[_bi]
        _rj = radii[_bj]
        _start = pos[_bi] + _d * (_ri * 0.9)[:, None]
        _end = pos[_bj] - _d * (_rj * 0.9)[:, None]
        _dot_check = ((_end - _start) * _d).sum(axis=1)
        _valid &= _dot_check > 0
        # Vectorized 2D projection
        _sx = canvas_w / 2 + scale * (_start[:, 0] - cx)
        _sy = canvas_h / 2 - scale * (_start[:, 1] - cy)
        _ex = canvas_w / 2 + scale * (_end[:, 0] - cx)
        _ey = canvas_h / 2 - scale * (_end[:, 1] - cy)
        _ddx = _ex - _sx
        _ddy = _ey - _sy
        _ln = np.sqrt(_ddx * _ddx + _ddy * _ddy)
        _valid &= _ln >= 1
        _ppx = np.zeros_like(_ln)
        _ppy = np.zeros_like(_ln)
        _ppx[_valid] = -_ddy[_valid] / _ln[_valid]
        _ppy[_valid] = _ddx[_valid] / _ln[_valid]
        for k, (first, second, attrs) in enumerate(bonds):
            if first == second or first in hidden or second in hidden or attrs.opacity < 0.01:
                continue
            g = (
                (float(_sx[k]), float(_sy[k]), float(_ex[k]), float(_ey[k]), float(_ppx[k]), float(_ppy[k]))
                if _valid[k]
                else None
            )
            back, front = first, second
            if _z_rank[first] > _z_rank[second]:
                back, front = second, first
                if g is not None:
                    x1, y1, x2, y2, px, py = g
                    g = (x2, y2, x1, y1, -px, -py)
            # Discs split outline/fill around the atom; skeletal glyphs run once.
            fill_phase = (
                "fill"
                if not attrs.config.skeletal_style and atoms[first].atom_scale > 0 and atoms[second].atom_scale > 0
                else "both"
            )
            bond_schedule.setdefault(back, []).append((front, attrs, g, fill_phase))
        for outgoing in bond_schedule.values():
            outgoing.sort(key=lambda bond: _z_rank[bond[0]])

    _molecule_insert_idx = len(svg)

    # Interlocking primary atom spheres (--config vdw): pre-compute the
    # visibility polygon for each atom that 2D-overlaps a neighbour.  Atoms
    # with no overlap stay None and emit as plain <circle>.
    _atom_polys: list[np.ndarray | None] | None = None
    if cfg.atom_interlocking and n > 0:
        _il_radii = radii.copy()
        if hidden:
            _il_radii[list(hidden)] = 0.0
        _atom_polys = compute_interlock_polygons(pos, _il_radii, samples=cfg.vdw_interlock_samples)
    for ai in z_order:
        # Flush all vectors whose origin depth <= this atom's depth.  The hidden
        # check is intentionally after the flush so hidden atoms still act as
        # depth markers, keeping vector z-ordering correct.
        while (
            _pv_pos < len(_pending_vecs)
            and _vec_origins[_pending_vecs[_pv_pos]][2] <= pos[ai][2] + _vec_depth_tolerance
        ):
            vi = _pending_vecs[_pv_pos]
            va = cfg.vectors[vi]
            if not va.draw_on_top:
                # Interleaved: draw shaft now, head later if front-protruding
                _fs = (va.font_size * scale_ratio) if va.font_size is not None else _fs_vec
                _lw = (va.width * scale_ratio) if va.width is not None else _vec_lw
                _draw_arrow_svg(
                    svg,
                    _vec_tail3d[vi],
                    _vec_tip3d[vi],
                    va.color,
                    va.label,
                    _lw,
                    _fs,
                    scale,
                    cx,
                    cy,
                    canvas_w,
                    canvas_h,
                    draw_head=not _vec_head_front[vi],
                )
            _pv_pos += 1

        if ai in hidden:
            continue

        # Drain surface overlays (NCI / pore / MO) that belong behind this atom
        if _overlays:
            _drain_overlays(float(pos[ai][2]))

        is_image = _is_image[ai]
        _outgoing_bonds = bond_schedule.get(ai, ())

        # Phase 1 — outlines first; atom disc next will mask the central join.
        for aj_int, battrs, geometry, fill_phase in _outgoing_bonds:
            if fill_phase == "fill" and battrs.outline_color and battrs.outline_width > 0:
                add_bond(ai, aj_int, battrs, geometry, phase="outline")

        xi, yi = _px[ai], _py[ai]
        atom_op = atoms[ai].opacity
        op_attr_atom = f' opacity="{atom_op:.2f}"' if atom_op < 1.0 else ""

        # Atom graphics / labels — per-atom config for style regions.
        # NCI centroid nodes ("*") are structural overlays — always use the
        # base config so they stay visible regardless of region styling.
        acfg = atom_styles[ai]
        _atom_layer_start = len(svg)
        if acfg.skeletal_style:
            if not is_image:
                skeletal_atom_svg(
                    svg,
                    ai,
                    xi,
                    yi,
                    symbols=symbols,
                    colors=colors,
                    fs_label=fs_label,
                    fog_enabled=cfg.fog,
                    fog_col=fog_col,
                    fog_f=fog_f,
                    label_color_override=acfg.skeletal_label_color,
                )
        else:
            # Atom circle (gradient or flat fill).  When this atom has an
            # interlock polygon (overlaps a neighbour in 2D), the main fill
            # is a <polygon>; otherwise a <circle>.  Glow stays a circle —
            # it's a blurred background, not a hard silhouette.
            dof_attr = f' filter="url(#dof{dof_buckets[ai]})"' if cfg.dof else ""
            _poly_xy = _atom_polys[ai] if _atom_polys is not None else None
            glyph_radius, glyph_stroke, _stroke_atom, _grad_ai = _atom_glyph(
                graph.nodes[ai], cfg, ref_scale, has_solid_bond=ai in _has_solid_bond, interlocked=_poly_xy is not None
            )
            _r_px, _sw_ai = glyph_radius * scale, glyph_stroke * scale_ratio
            if _poly_xy is not None:
                _pxs = canvas_w / 2 + scale * (_poly_xy[:, 0] - cx)
                _pys = canvas_h / 2 - scale * (_poly_xy[:, 1] - cy)
                _pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(_pxs, _pys, strict=True))
                _shape_geom = f'<polygon points="{_pts_str}"'
            else:
                _shape_geom = f'<circle cx="{xi:.1f}" cy="{yi:.1f}" r="{_r_px:.1f}"'

            if ai in glow_indices:
                _glow_fill = colors[ai].blend(WHITE, acfg.atom_wash).hex if acfg.atom_wash > 0 else _color_hex[ai]
                if cfg.fog:
                    _glow_fill = blend_fog(_glow_fill, fog_col, fog_f[ai])
                svg.append(
                    f'  <circle cx="{xi:.1f}" cy="{yi:.1f}" r="{_r_px:.1f}" '
                    f'fill="{_glow_fill}" filter="url(#glow)"{op_attr_atom}/>'
                )
            if _grad_ai and acfg.gradient == "bands" and _poly_xy is not None:
                fs_atom = blend_fog(_stroke_atom, fog_col, fog_f[ai]) if cfg.fog else _stroke_atom
                svg.append(
                    "  "
                    + _banded_polygon_svg(
                        np.column_stack((_pxs, _pys)),
                        _r_px,
                        get_band_colors(colors[ai], acfg, acfg.atom_gradient_strength),
                        stroke_attr=f' stroke="{fs_atom}" stroke-width="{_sw_ai:.1f}"' if _sw_ai > 0 else "",
                        group_attr=op_attr_atom + dof_attr,
                        fog_color=fog_col if cfg.fog else None,
                        fog_factor=fog_f[ai] if cfg.fog else 0.0,
                    )
                )
            elif _grad_ai:
                # Inline gradient def when no shared def exists for this atom:
                # interlock polygons (anchored at sphere centre, not the
                # polygon's bounding box), or tube/wire dot fallbacks promoted
                # to gradient without cfg.gradient being set.
                if _poly_xy is not None or not acfg.gradient:
                    stops = _sphere_gradient_stops(
                        colors[ai],
                        acfg,
                        acfg.atom_gradient_strength,
                        user_space=True,
                        fog_color=fog_col if cfg.fog else None,
                        fog_factor=fog_f[ai] if cfg.fog else 0.0,
                    )
                    grad_id = f"p{ai}"
                    svg.append("  " + _sphere_gradient_def(grad_id, stops, sphere=(xi, yi, _r_px)))
                    fs_atom = blend_fog(_stroke_atom, fog_col, fog_f[ai]) if cfg.fog else _stroke_atom
                else:
                    fog_amount = fog_f[ai] if cfg.fog else 0.0
                    key = (
                        _color_hex[ai],
                        acfg.hue_shift_factor,
                        acfg.light_shift_factor,
                        acfg.saturation_shift_factor,
                        acfg.atom_gradient_strength,
                        acfg.gradient,
                        acfg.gradient_bands,
                        fog_amount,
                    )
                    grad_id = atom_material_ids.get(key)
                    if grad_id is None:
                        grad_id = f"g{len(atom_material_ids)}"
                        atom_material_ids[key] = grad_id
                        stops = _sphere_gradient_stops(
                            colors[ai],
                            acfg,
                            acfg.atom_gradient_strength,
                            fog_color=fog_col if cfg.fog else None,
                            fog_factor=fog_amount,
                        )
                        atom_material_defs.append(
                            "    " + _sphere_gradient_def(grad_id, stops, banded=acfg.gradient == "bands")
                        )
                    fs_atom = blend_fog(atoms[ai].stroke_color, fog_col, fog_amount) if cfg.fog else _stroke_atom
                svg.append(
                    f"  {_shape_geom} "
                    f'fill="url(#{grad_id})" stroke="{fs_atom}" stroke-width="{_sw_ai:.1f}"{op_attr_atom}{dof_attr}/>'
                )
            else:
                fill = colors[ai].blend(WHITE, acfg.atom_wash).hex if acfg.atom_wash > 0 else _color_hex[ai]
                stroke = _stroke_atom
                if cfg.fog:
                    fill = blend_fog(fill, fog_col, fog_f[ai])
                    stroke = blend_fog(stroke, fog_col, fog_f[ai])
                svg.append(
                    f"  {_shape_geom} "
                    f'fill="{fill}" stroke="{stroke}" stroke-width="{_sw_ai:.1f}"{op_attr_atom}{dof_attr}/>'
                )

            # Atom index label — depth-sorted with atom so nearer atoms occlude it
            # (skip for image atoms — labels would be confusing)
            if cfg.show_indices and not is_image:
                fmt = cfg.idx_format
                sym = symbols[ai]
                if fmt == "sn":
                    idx_text = f"{sym}{ai + 1}"
                elif fmt == "s":
                    idx_text = sym
                else:  # "n"
                    idx_text = str(ai + 1)
                svg.append(_text_svg(xi, yi, idx_text, fs_label, cfg.label_color, halo=False))
            # Defer this atom's layers when its config has atoms_above_bonds
            if acfg.atoms_above_bonds and len(svg) > _atom_layer_start:
                _deferred_atom_layers.extend(svg[_atom_layer_start:])
                del svg[_atom_layer_start:]

        # Phase 2 — fills on top of the atom disc (stick-into-ball).  No
        # disc: phase="both" also emits the back-layer outline.
        for aj_int, battrs, geometry, fill_phase in _outgoing_bonds:
            add_bond(ai, aj_int, battrs, geometry, phase=fill_phase)

    # Insert edge stroke shadow layer at the base of the molecule group
    if _bond_outline_layer:
        svg[_molecule_insert_idx:_molecule_insert_idx] = _bond_outline_layer

    # Drain any remaining surface overlays (z_depth > frontmost atom)
    if _overlays:
        _drain_overlays(float("inf"))

    # Flush any vectors whose origin is in front of all atoms
    while _pv_pos < len(_pending_vecs):
        vi = _pending_vecs[_pv_pos]
        va = cfg.vectors[vi]
        if not va.draw_on_top:
            _fs = (va.font_size * scale_ratio) if va.font_size is not None else _fs_vec
            _lw = (va.width * scale_ratio) if va.width is not None else _vec_lw
            _draw_arrow_svg(
                svg, _vec_tail3d[vi], _vec_tip3d[vi], va.color, va.label, _lw, _fs, scale, cx, cy, canvas_w, canvas_h
            )
        _pv_pos += 1
    if _deferred_atom_layers:
        svg.extend(_deferred_atom_layers)

    # --- Second pass: redraw arrowheads that protrude in front of their host atom ---
    # These were skipped in the first pass (_draw_vector_arrow) so that the shaft
    # is still painter-sorted correctly, but the head must appear on top of the atom.
    if cfg.vectors:
        for vi in range(len(cfg.vectors)):
            va = cfg.vectors[vi]
            if not va.draw_on_top and _vec_head_front[vi]:
                _fs = (va.font_size * scale_ratio) if va.font_size is not None else _fs_vec
                _lw = (va.width * scale_ratio) if va.width is not None else _vec_lw
                _draw_arrow_svg(
                    svg,
                    _vec_tail3d[vi],
                    _vec_tip3d[vi],
                    va.color,
                    va.label,
                    _lw,
                    _fs,
                    scale,
                    cx,
                    cy,
                    canvas_w,
                    canvas_h,
                    draw_shaft=False,
                )

    # --- Density surface (stacked z-layers on top of molecule) ---
    if cfg.dens_contours is not None:
        svg.extend(
            dens_layers_svg(
                cfg.dens_contours,
                cfg.surface_opacity,
                scale,
                cx,
                cy,
                canvas_w,
                canvas_h,
                surface_style=cfg.surface_style,
                stroke_width=_mesh_sw,
                mesh_inner_width=_mesh_inner_sw,
            )
        )

    # --- ESP surface (embedded heatmap on top of molecule) ---
    if cfg.esp_surface is not None:
        from xyzrender.esp import esp_surface_svg

        svg.extend(esp_surface_svg(cfg.esp_surface, scale, cx, cy, canvas_w, canvas_h, cfg.surface_opacity))

    # VdW surface overlay — on top of molecule, group opacity for proper occlusion
    if vdw_set:
        svg.append(f'  <g opacity="{cfg.vdw_opacity}">')
        # Interlocking: compute visibility polygons once for the active VdW set,
        # then per atom emit polygon (overlap) or <circle> (singleton).
        _interlock_polys: list[np.ndarray | None] | None = None
        if cfg.vdw_interlocking and vdw_set:
            _active = np.array(sorted(vdw_set), dtype=np.intp)
            if _active.size:
                _vdw_r3d = vdw_radii[_active]
                _polys_sub = compute_interlock_polygons(pos[_active], _vdw_r3d, samples=cfg.vdw_interlock_samples)
                _interlock_polys = [None] * n
                for k, ai in enumerate(_active.tolist()):
                    _interlock_polys[ai] = _polys_sub[k]
        # Overlay width is bound; its colour keeps the independent global fallback.
        _vdw_sc = cfg.vdw_outline_color if cfg.vdw_outline_color is not None else cfg.atom_stroke_color
        _vdw_grad_counter = itertools.count()
        vdw_material_ids: dict[str, str] = {}
        for ai in z_order:
            if ai not in vdw_set:
                continue
            _vdw_sw = atoms[ai].vdw_stroke_width * scale_ratio
            stroke_attr = ""
            if _vdw_sw > 0:
                _stroke_col = _color_hex[ai] if _vdw_sc == "atom" else _vdw_sc
                stroke_attr = f' stroke="{_stroke_col}" stroke-width="{_vdw_sw:.1f}" stroke-linejoin="round"'
            poly = _interlock_polys[ai] if _interlock_polys is not None else None
            if poly is not None:
                xi, yi = project_point(pos[ai], scale, cx, cy, canvas_w, canvas_h)
                vr = vdw_radii[ai] * scale
                xs = canvas_w / 2 + scale * (poly[:, 0] - cx)
                ys = canvas_h / 2 - scale * (poly[:, 1] - cy)
                if cfg.gradient == "bands":
                    svg.append(
                        "    "
                        + _banded_polygon_svg(
                            np.column_stack((xs, ys)),
                            vr,
                            get_band_colors(colors[ai], cfg, cfg.vdw_gradient_strength),
                            stroke_attr=stroke_attr,
                        )
                    )
                else:
                    stops = _sphere_gradient_stops(
                        colors[ai], cfg, cfg.vdw_gradient_strength, vdw=True, user_space=True
                    )
                    gid = f"vgi{next(_vdw_grad_counter)}"
                    svg.append("    " + _sphere_gradient_def(gid, stops, sphere=(xi, yi, vr)))
                    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))
                    svg.append(f'    <polygon points="{pts}" fill="url(#{gid})"{stroke_attr}/>')
            else:
                color = _color_hex[ai]
                gid = vdw_material_ids.get(color)
                if gid is None:
                    gid = f"vg{len(vdw_material_ids)}"
                    vdw_material_ids[color] = gid
                    stops = _sphere_gradient_stops(colors[ai], cfg, cfg.vdw_gradient_strength, vdw=True)
                    definition = _sphere_gradient_def(gid, stops, banded=cfg.gradient == "bands")
                    svg.append(f"    <defs>{definition}</defs>")
                vr = vdw_radii[ai] * scale
                xi, yi = project_point(pos[ai], scale, cx, cy, canvas_w, canvas_h)
                svg.append(f'    <circle cx="{xi:.1f}" cy="{yi:.1f}" r="{vr:.1f}" fill="url(#{gid})"{stroke_attr}/>')
        svg.append("  </g>")

    # --- Annotations (bond/angle/dihedral/custom labels, always on top) ---
    has_annotations = bool(cfg.annotations)
    if has_annotations:
        svg.extend(
            _annotations_svg(cfg, pos, hidden, scale, cx, cy, canvas_w, canvas_h, fog_f, fog_col, bw, fs_label, radii)
        )

    # --- Final pass: Vectors with draw_on_top=True ---
    if cfg.vectors:
        for vi, va in enumerate(cfg.vectors):
            if va.draw_on_top:
                _fs = (va.font_size * scale_ratio) if va.font_size is not None else _fs_vec
                _lw = (va.width * scale_ratio) if va.width is not None else _vec_lw
                _draw_arrow_svg(
                    svg,
                    _vec_tail3d[vi],
                    _vec_tip3d[vi],
                    va.color,
                    va.label,
                    _lw,
                    _fs,
                    scale,
                    cx,
                    cy,
                    canvas_w,
                    canvas_h,
                )

    # --- Colorbar (right side) ---
    if cfg.cbar and cbar_vmin is not None and cbar_vmax is not None and cbar_palette is not None:
        svg.extend(
            colorbar_svg(
                cbar_vmin,
                cbar_vmax,
                cbar_palette,
                canvas_w,
                canvas_h,
                fs_label,
                cfg.label_color,
                unit=cfg.cbar_unit,
            )
        )

    if atom_material_defs:
        svg[_atom_defs_index:_atom_defs_index] = ["  <defs>", *atom_material_defs, "  </defs>"]
    svg.append("</svg>")
    raw = "\n".join(svg)
    # Prefix document-global SVG IDs so notebook outputs cannot affect one another.
    if _unique_ids:
        p = f"x{uuid4().hex}"
        raw = raw.replace('id="', f'id="{p}')
        raw = raw.replace('href="#', f'href="#{p}')
        raw = raw.replace("url(#", f"url(#{p}")
    return raw


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _draw_arrow_svg(
    svg: list[str],
    tail3d: np.ndarray,
    tip3d: np.ndarray,
    color: str,
    label: str,
    lw: float,
    fs: float,
    scale: float,
    cx: float,
    cy: float,
    cw: float,
    ch: float,
    draw_shaft: bool = True,
    draw_head: bool = True,
) -> None:
    """SVG arrow rendering.

    When the 2D projected length is shorter than the arrowhead size, a dot
    (tip facing viewer) or 'x' (tip facing away) is drawn instead and the
    label is suppressed.  The label reappears automatically once the arrow
    is long enough to draw a proper arrowhead, where it is centred on the
    arrowhead tip.
    """
    ox, oy = project_point(tail3d, scale, cx, cy, cw, ch)
    tx, ty = project_point(tip3d, scale, cx, cy, cw, ch)
    dx, dy = tx - ox, ty - oy
    px_len = (dx * dx + dy * dy) ** 0.5
    arr = max(lw * 3.5, 7.0)

    # If the projected length is shorter than the arrowhead itself, draw a dot or
    # 'x' and suppress the label.
    if px_len < arr:
        if tip3d[2] > tail3d[2]:
            # Facing viewer: draw a dot
            r = max(lw * 0.8, 2.0)
            svg.append(f'  <circle cx="{ox:.1f}" cy="{oy:.1f}" r="{r:.1f}" fill="{color}"/>')
        else:
            # Facing away: draw an 'x'
            r = max(lw * 0.8, 2.0)
            svg.append(
                f'  <line x1="{ox - r:.1f}" y1="{oy - r:.1f}" x2="{ox + r:.1f}" y2="{oy + r:.1f}" '
                f'stroke="{color}" stroke-width="{lw:.1f}" stroke-linecap="round"/>'
            )
            svg.append(
                f'  <line x1="{ox - r:.1f}" y1="{oy + r:.1f}" x2="{ox + r:.1f}" y2="{oy - r:.1f}" '
                f'stroke="{color}" stroke-width="{lw:.1f}" stroke-linecap="round"/>'
            )
        return

    if draw_shaft:
        # Stop shaft at arrowhead base so the round linecap doesn't poke through the head
        frac = max(0.0, 1.0 - arr / px_len)
        sx, sy = ox + dx * frac, oy + dy * frac
        svg.append(
            f'  <line x1="{ox:.1f}" y1="{oy:.1f}" x2="{sx:.1f}" y2="{sy:.1f}" '
            f'stroke="{color}" stroke-width="{lw:.1f}" stroke-linecap="round"/>'
        )

    if draw_head:
        nvx, nvy = dx / px_len, dy / px_len
        pvx, pvy = -nvy, nvx
        p1x = tx - nvx * arr + pvx * arr * 0.38
        p1y = ty - nvy * arr + pvy * arr * 0.38
        p2x = tx - nvx * arr - pvx * arr * 0.38
        p2y = ty - nvy * arr - pvy * arr * 0.38
        svg.append(f'  <polygon points="{tx:.1f},{ty:.1f} {p1x:.1f},{p1y:.1f} {p2x:.1f},{p2y:.1f}" fill="{color}"/>')
        if label:
            sep = fs * 0.65
            lx = tx + nvx * sep
            ly = ty + nvy * sep + fs * 0.35
            escaped_label = html.escape(label, quote=False)
            svg.append(
                f'  <text x="{lx:.1f}" y="{ly:.1f}" font-size="{fs:.1f}" fill="{color}" '
                f'font-family="Arial,sans-serif" text-anchor="middle" font-weight="bold">{escaped_label}</text>'
            )


def _text_svg(x: float, y: float, text: str, font_size: float, color: str, *, halo: bool = True) -> str:
    """SVG <text> element, bold, with optional white halo for legibility over bond lines.

    Halo is rendered as a separate stroke-only element underneath rather than via
    ``paint-order:stroke`` which is unsupported by CairoSVG (breaks PNG/PDF export).
    """
    escaped = html.escape(text, quote=False)
    attrs = (
        f'x="{x:.1f}" y="{y:.1f}" font-family="monospace" font-size="{font_size:.1f}px" '
        f'font-weight="bold" text-anchor="middle" dominant-baseline="central"'
    )
    if halo:
        sw = font_size * 0.35
        return (
            f'  <text {attrs} fill="#ffffff" stroke="#ffffff" '
            f'stroke-width="{sw:.1f}" stroke-linejoin="round">{escaped}</text>\n'
            f'  <text {attrs} fill="{color}">{escaped}</text>'
        )
    return f'  <text {attrs} fill="{color}">{escaped}</text>'


# Palette for dihedral path segments — distinct, never white
_DIHEDRAL_PALETTE = ["#984ea3", "#458f41", "#3177b0", "#a72d2f", "#A46424"]


def _annotations_svg(
    cfg: RenderConfig,
    pos: np.ndarray,
    hidden: set,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    fog_f: np.ndarray,
    fog_col: Color,
    bw: float,
    fs: float,
    radii: np.ndarray,
) -> list[str]:
    """Render all annotation elements as a flat list of SVG strings."""
    from xyzrender.annotations import AngleLabel, AtomValueLabel, BondLabel, CentroidLabel, DihedralLabel

    svg: list[str] = []
    col = cfg.label_color

    # Separate passes for each annotation type
    dihedral_idx = 0
    for ann in cfg.annotations:
        if isinstance(ann, AtomValueLabel):
            xi, yi = project_point(pos[ann.index], scale, cx, cy, canvas_w, canvas_h)
            if ann.on_atom:
                # NB: overlaps with --idx labels which also render at (xi, yi);
                # use on_atom=False (--stereo label) when combining with --idx.
                svg.append(_text_svg(xi, yi, ann.text, fs, col))
            else:
                svg.append(_text_svg(xi, yi + fs * cfg.label_offset, ann.text, fs, col))

        elif isinstance(ann, BondLabel):
            mi = (pos[ann.i] + pos[ann.j]) / 2
            mx, my = project_point(mi, scale, cx, cy, canvas_w, canvas_h)
            # Perpendicular offset so label doesn't overlap bond line
            xi, yi = project_point(pos[ann.i], scale, cx, cy, canvas_w, canvas_h)
            xj, yj = project_point(pos[ann.j], scale, cx, cy, canvas_w, canvas_h)
            dx, dy = xj - xi, yj - yi
            ln = (dx * dx + dy * dy) ** 0.5
            bl_off = fs * cfg.label_offset
            if ln > 1e-3:
                px_off, py_off = dy / ln * bl_off, -dx / ln * bl_off
            else:
                px_off, py_off = 0.0, bl_off
            svg.append(_text_svg(mx + px_off, my + py_off, ann.text, fs, col))

        elif isinstance(ann, AngleLabel):
            xi, yi = project_point(pos[ann.i], scale, cx, cy, canvas_w, canvas_h)
            xj, yj = project_point(pos[ann.j], scale, cx, cy, canvas_w, canvas_h)
            xk, yk = project_point(pos[ann.k], scale, cx, cy, canvas_w, canvas_h)

            # 2D vectors from center j toward i and k
            vi = np.array([xi - xj, yi - yj])
            vk = np.array([xk - xj, yk - yj])
            li, lk = np.linalg.norm(vi), np.linalg.norm(vk)
            if li < 1e-3 or lk < 1e-3:
                continue
            vi_hat = vi / li
            vk_hat = vk / lk

            arc_r = radii[ann.j] * scale * 1.5  # scaled with the vertex atom radius

            # Arc endpoints on the unit circle around j
            sx = xj + arc_r * vi_hat[0]
            sy = yj + arc_r * vi_hat[1]
            ex = xj + arc_r * vk_hat[0]
            ey = yj + arc_r * vk_hat[1]

            # Sweep direction: go from vi to vk the short way (inside of angle)
            cross = vi_hat[0] * vk_hat[1] - vi_hat[1] * vk_hat[0]
            sweep = 1 if cross > 0 else 0

            arc = f"M {sx:.1f},{sy:.1f} A {arc_r:.1f},{arc_r:.1f} 0 0,{sweep} {ex:.1f},{ey:.1f}"
            svg.append(
                f'  <path d="{arc}" fill="none" stroke="{col}"'
                f' stroke-width="{bw * 0.5:.1f}"'
                f' stroke-dasharray="{bw * 0.8:.1f},{bw * 1.0:.1f}" stroke-linecap="round"/>'
            )

            # Text at bisector, beyond the arc; distance scales with label_offset
            mid = vi_hat + vk_hat
            mid_len = np.linalg.norm(mid)
            if mid_len > 1e-6:
                mid_hat = mid / mid_len
            else:
                mid_hat = np.array([-vi_hat[1], vi_hat[0]])
            tx = xj + (arc_r + fs * cfg.label_offset * 0.5) * mid_hat[0]
            ty = yj + (arc_r + fs * cfg.label_offset * 0.75) * mid_hat[1]
            svg.append(_text_svg(tx, ty, ann.text, fs, col))

        elif isinstance(ann, DihedralLabel):
            seg_color = _DIHEDRAL_PALETTE[dihedral_idx % len(_DIHEDRAL_PALETTE)]
            dihedral_idx += 1

            # Draw 3 segments: i-j, j-k, k-m, each fog-blended by segment midpoint depth
            atoms_seq = [ann.i, ann.j, ann.k, ann.m]
            for seg_a, seg_b in itertools.pairwise(atoms_seq):
                xa, ya = project_point(pos[seg_a], scale, cx, cy, canvas_w, canvas_h)
                xb, yb = project_point(pos[seg_b], scale, cx, cy, canvas_w, canvas_h)
                seg_col = seg_color
                if cfg.fog:
                    avg_fog = (fog_f[seg_a] + fog_f[seg_b]) / 2
                    seg_col = blend_fog(seg_color, fog_col, avg_fog)
                svg.append(
                    f'  <line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" '
                    f'stroke="{seg_col}" stroke-width="{bw * 0.5:.1f}" stroke-linecap="round" '
                    f'stroke-dasharray="{bw * 1.0:.1f},{bw * 1.25:.1f}"/>'
                )

            # Text near j-k midpoint, perpendicular offset opposite to BondLabel
            mid_jk = (pos[ann.j] + pos[ann.k]) / 2
            mx, my = project_point(mid_jk, scale, cx, cy, canvas_w, canvas_h)
            xj2, yj2 = project_point(pos[ann.j], scale, cx, cy, canvas_w, canvas_h)
            xk2, yk2 = project_point(pos[ann.k], scale, cx, cy, canvas_w, canvas_h)
            ddx, ddy = xk2 - xj2, yk2 - yj2
            dln = (ddx * ddx + ddy * ddy) ** 0.5
            doff = fs * cfg.label_offset * 0.5
            if dln > 1e-3:
                dpx, dpy = -ddy / dln * doff, ddx / dln * doff
            else:
                dpx, dpy = 0.0, -doff
            svg.append(_text_svg(mx + dpx, my + dpy, ann.text, fs, col))

        elif isinstance(ann, CentroidLabel):
            centroid = pos[list(ann.atoms)].mean(axis=0)
            cx2, cy2 = project_point(centroid, scale, cx, cy, canvas_w, canvas_h)
            svg.append(_text_svg(cx2, cy2, ann.text, fs, col))

    return svg
