"""SVG renderer for molecular structures."""

from __future__ import annotations

import copy
import html
import itertools
import logging
import math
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

    from xyzrender.types import AtomAppearance, VectorArrow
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


@dataclass(frozen=True)
class _BondCapsule:
    """Projected 2D solid bond capsule used for analytical tube-outline visibility clipping."""

    ai: int
    aj: int
    x1: float
    y1: float
    x2: float
    y2: float
    z1: float
    z2: float
    r_fill: float
    stroke_w: float
    stroke_i: str
    stroke_j: str
    op_attr: str
    opaque: bool
    needs_outline: bool
    band: int


@dataclass
class _PaintContext:
    """Shared read-only projection data and mutable def/layer buffers for one SVG paint."""

    graph: nx.Graph
    cfg: RenderConfig
    pos: np.ndarray
    symbols: list[str]
    atoms: list[AtomAppearance]
    colors: list[Color]
    color_hex: list[str]
    bond_endpoint_hex: list[str]
    raw_vdw: np.ndarray
    radii: np.ndarray
    px: np.ndarray
    py: np.ndarray
    is_image: list[bool]
    has_solid_bond: set[int]
    aromatic_rings: list[set[int]]
    scale: float
    cx: float
    cy: float
    canvas_w: int
    canvas_h: int
    ref_scale: float
    scale_ratio: float
    bw: float
    fs_label: float
    fog_f: np.ndarray
    fog_col: Color
    dof_buckets: list[int]
    glow_indices: set[int]
    atom_material_ids: dict[tuple, str]
    atom_material_defs: list[str]
    bond_outline_layer: list[str]
    bond_capsules: list[_BondCapsule]
    collect_capsules: bool
    capsule_band: int
    bs_counter: itertools.count
    shade_color_cache: dict[tuple[str, float, float, float, float], tuple[str, str]]


def _convex_hull_svg(ctx: _PaintContext, bonds: list[tuple[int, int, BondAppearance]]) -> list[str]:
    """Emit convex hull facets and optional non-bond hull edges behind the molecule."""
    cfg = ctx.cfg
    if not cfg.show_convex_hull:
        return []

    n = len(ctx.symbols)
    palette = [resolve_color(c) for c in cfg.hull_colors]
    hull_color_hex = palette[0]
    per_color: list[str] | None = None
    subsets = normalize_hull_subsets(cfg.hull_atom_indices) if cfg.hull_atom_indices is not None else None
    vertex_sets = cfg.hull_vertex_sets

    if vertex_sets:
        all_facets: list[tuple[np.ndarray, float]] = []
        subset_indices: list[int] = []
        for idx, verts in enumerate(vertex_sets):
            pts = np.asarray(verts, dtype=float)
            sub_facets = get_silhouette_polygon(pts)
            all_facets.extend(sub_facets)
            subset_indices.extend([idx] * len(sub_facets))
        facets = all_facets
        if subset_indices:
            with_idx = sorted(zip(all_facets, subset_indices, strict=True), key=lambda x: x[0][1])
            facets = [f for f, _ in with_idx]
            per_color = [palette[si % len(palette)] for _, si in with_idx]
    elif subsets:
        all_facets = []
        subset_indices = []
        for idx, subset in enumerate(subsets):
            if cfg.hull_ordered:
                valid = [i for i in subset if 0 <= i < n]
                sub_facets = get_ring_facets(ctx.pos, valid)
            else:
                include_mask = np.zeros(n, dtype=bool)
                for i in subset:
                    if 0 <= i < n:
                        include_mask[i] = True
                sub_facets = get_silhouette_polygon(ctx.pos, include_mask)
            all_facets.extend(sub_facets)
            subset_indices.extend([idx] * len(sub_facets))
        facets = all_facets
        if subset_indices:
            with_idx = sorted(zip(all_facets, subset_indices, strict=True), key=lambda x: x[0][1])
            facets = [f for f, _ in with_idx]
            per_color = [palette[si % len(palette)] for _, si in with_idx]
    elif subsets is None:
        include_mask = np.array([s not in ("*", "H") for s in ctx.symbols]) if n > 0 else None
        facets = get_silhouette_polygon(ctx.pos, include_mask)
    else:
        facets = []

    out: list[str] = []
    if facets:
        out.extend(
            hull_facets_svg(
                facets,
                hull_color_hex,
                cfg.hull_opacity,
                ctx.scale,
                ctx.cx,
                ctx.cy,
                ctx.canvas_w,
                ctx.canvas_h,
                per_facet_color_hex=per_color,
            )
        )

    if not cfg.show_hull_edges:
        return out

    bond_pairs = {(i, j) for i, j, _ in bonds}
    hull_edges_with_z: list[tuple[tuple[np.ndarray, np.ndarray], float, str]] = []
    if vertex_sets:
        for sidx, verts in enumerate(vertex_sets):
            sub_color = _hull_edge_stroke(palette[sidx % len(palette)])
            pts = np.asarray(verts, dtype=float)
            for ni, nj in get_convex_hull_edges_silhouette(pts):
                p1, p2 = pts[ni], pts[nj]
                hull_edges_with_z.append(((p1, p2), float(p1[2] + p2[2]) / 2.0, sub_color))
    elif subsets:
        for sidx, subset in enumerate(subsets):
            sub_color = _hull_edge_stroke(palette[sidx % len(palette)])
            if cfg.hull_ordered:
                edges = get_ring_edges([i for i in subset if 0 <= i < n])
            else:
                include_mask = np.zeros(n, dtype=bool)
                for i in subset:
                    if 0 <= i < n:
                        include_mask[i] = True
                edges = get_convex_hull_edges_silhouette(ctx.pos, include_mask)
            for ni, nj in edges:
                if (ni, nj) in bond_pairs:
                    continue
                hull_edges_with_z.append(
                    ((ctx.pos[ni], ctx.pos[nj]), float(ctx.pos[ni][2] + ctx.pos[nj][2]) / 2.0, sub_color)
                )
    elif subsets is None:
        include_mask = np.array([s not in ("*", "H") for s in ctx.symbols]) if n > 0 else None
        edge_hex = _hull_edge_stroke(hull_color_hex)
        for ni, nj in get_convex_hull_edges_silhouette(ctx.pos, include_mask):
            if (ni, nj) in bond_pairs:
                continue
            hull_edges_with_z.append(
                ((ctx.pos[ni], ctx.pos[nj]), float(ctx.pos[ni][2] + ctx.pos[nj][2]) / 2.0, edge_hex)
            )

    hull_edges_with_z.sort(key=lambda x: x[1])
    hull_lw = max(ctx.bw * cfg.hull_edge_width_ratio, 1.0)
    for (p1, p2), _, edge_color in hull_edges_with_z:
        x1, y1 = project_point(p1, ctx.scale, ctx.cx, ctx.cy, ctx.canvas_w, ctx.canvas_h)
        x2, y2 = project_point(p2, ctx.scale, ctx.cx, ctx.cy, ctx.canvas_w, ctx.canvas_h)
        out.append(
            f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{edge_color}" stroke-width="{hull_lw:.1f}" stroke-linecap="round" '
            f'stroke-opacity="{cfg.hull_opacity:.3f}"/>'
        )
    return out


def _cell_box_svg(ctx: _PaintContext) -> list[str]:
    """Emit the 12 dashed unit-cell box edges behind atoms and bonds."""
    cfg = ctx.cfg
    if cfg.cell_data is None or not cfg.show_cell:
        return []

    a_vec, b_vec, c_vec = cfg.cell_data.lattice[0], cfg.cell_data.lattice[1], cfg.cell_data.lattice[2]
    orig3d = cfg.cell_data.cell_origin
    verts = {
        (i, j, k): project_point(
            orig3d + i * a_vec + j * b_vec + k * c_vec,
            ctx.scale,
            ctx.cx,
            ctx.cy,
            ctx.canvas_w,
            ctx.canvas_h,
        )
        for i, j, k in itertools.product((0, 1), repeat=3)
    }
    cell_lw = cfg.cell_line_width * ctx.scale_ratio
    cell_dash = f"{cell_lw * 2.5:.1f},{cell_lw * 3.0:.1f}"
    out = ["  <!-- cell box -->"]
    edge_pairs = [
        *((verts[(0, j, k)], verts[(1, j, k)]) for j, k in itertools.product((0, 1), repeat=2)),
        *((verts[(i, 0, k)], verts[(i, 1, k)]) for i, k in itertools.product((0, 1), repeat=2)),
        *((verts[(i, j, 0)], verts[(i, j, 1)]) for i, j in itertools.product((0, 1), repeat=2)),
    ]
    for (x1, y1), (x2, y2) in edge_pairs:
        out.append(
            f'  <line class="cell-edge" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{cfg.cell_color}" stroke-width="{cell_lw:.1f}" '
            f'stroke-dasharray="{cell_dash}" stroke-linecap="round"/>'
        )
    return out


def _build_depth_overlays(
    ctx: _PaintContext,
    svg: list[str],
    mesh_sw: float,
    mesh_inner_sw: float,
) -> list[tuple[float, list[str]]]:
    """Build the z-sorted queue of depth-interleaved overlays (NCI, pore spheres, MO lobes)."""
    cfg = ctx.cfg
    n = len(ctx.symbols)
    overlays: list[tuple[float, list[str]]] = []

    if cfg.nci_contours is not None:
        from xyzrender.nci import nci_lobe_svg_items, nci_static_svg_defs

        if cfg.nci_contours.raster_png:
            svg.extend(nci_static_svg_defs(cfg.nci_contours, ctx.scale, ctx.cx, ctx.cy, ctx.canvas_w, ctx.canvas_h))
        overlays.extend(
            nci_lobe_svg_items(
                cfg.nci_contours,
                cfg.surface_opacity,
                ctx.scale,
                ctx.cx,
                ctx.cy,
                ctx.canvas_w,
                ctx.canvas_h,
                surface_style=cfg.surface_style,
                stroke_width=mesh_sw,
                mesh_inner_width=mesh_inner_sw,
            )
        )

    if cfg.pore_spheres and cfg.pore_node_ids:
        from xyzrender.hull import pore_size_colors

        fp_colors = pore_size_colors(cfg.pore_node_ids, ctx.graph)
        pore_colors = fp_colors if len(set(fp_colors)) > 1 else [cfg.pore_sphere_color] * len(cfg.pore_node_ids)
        pore_grad_cache: dict[str, str] = {}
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
            pore_grad_cache[hex_color] = gid
            svg.append(
                f'    <radialGradient id="{gid}" cx=".5" cy=".5" fx=".33" fy=".33" r=".66">'
                f'<stop offset="0%" stop-color="{base.hex}"/>'
                f'<stop offset="100%" stop-color="{dark.hex}"/>'
                f"</radialGradient>"
            )
        svg.append("  </defs>")
        for pidx, p_node_ids in enumerate(cfg.pore_node_ids):
            if cfg.pore_centroids and cfg.pore_radii and pidx < len(cfg.pore_centroids):
                centroid = np.array(cfg.pore_centroids[pidx])
                radius = cfg.pore_radii[pidx]
            else:
                valid = [i for i in p_node_ids if 0 <= i < n]
                if len(valid) < 3:
                    continue
                ring_pos = ctx.pos[valid]
                centroid = ring_pos.mean(axis=0)
                radius = float(np.linalg.norm(ring_pos - centroid, axis=1).min()) * 0.7
            sx, sy = project_point(centroid, ctx.scale, ctx.cx, ctx.cy, ctx.canvas_w, ctx.canvas_h)
            sr = radius * ctx.scale
            gid = pore_grad_cache[pore_colors[pidx]]
            overlays.append(
                (
                    float(centroid[2]),
                    [
                        f'  <circle cx="{sx:.1f}" cy="{sy:.1f}" r="{sr:.1f}" '
                        f'fill="url(#{gid})" fill-opacity="{cfg.pore_sphere_opacity:.2f}" stroke="none"/>'
                    ],
                )
            )

    if cfg.mo_contours is not None:
        mo_fog_z_front = float(ctx.pos[:, 2].max())
        mo_fog_z_range = float(max(ctx.pos[:, 2].max() - ctx.pos[:, 2].min(), 1e-6))
        overlays.extend(
            mo_lobe_svg_items(
                cfg.mo_contours,
                cfg.surface_opacity,
                ctx.scale,
                ctx.cx,
                ctx.cy,
                ctx.canvas_w,
                ctx.canvas_h,
                surface_style=cfg.surface_style,
                stroke_width=mesh_sw,
                mesh_inner_width=mesh_inner_sw,
                flat=cfg.flat_mo,
                outline_width=cfg.mo_outline_width * ctx.scale_ratio,
                outline_color=cfg.mo_outline_color,
                atom_pos=ctx.pos,
                atom_radii=ctx.radii,
                fog_enabled=cfg.fog,
                fog_strength=cfg.fog_strength,
                fog_col=ctx.fog_col,
                fog_z_front=mo_fog_z_front,
                fog_z_range=mo_fog_z_range,
            )
        )

    # Stable sort preserves insertion order for ties, keeping NCI items coherent.
    overlays.sort(key=lambda x: x[0])
    return overlays


def _shaded_stroke(
    ctx: _PaintContext,
    svg: list[str],
    color_hex: str,
    lx1: float,
    ly1: float,
    lx2: float,
    ly2: float,
    w: float,
    lpx: float,
    lpy: float,
    shade_cfg: RenderConfig | None,
) -> str:
    """Return an SVG stroke value — flat colour or perpendicular cylinder-shading gradient."""
    if shade_cfg is None:
        return color_hex
    key = (
        color_hex,
        shade_cfg.bond_gradient_strength,
        shade_cfg.hue_shift_factor,
        shade_cfg.light_shift_factor,
        shade_cfg.saturation_shift_factor,
    )
    if key not in ctx.shade_color_cache:
        hi, _me, lo = get_gradient_colors(
            Color.from_str(color_hex), shade_cfg, strength=shade_cfg.bond_gradient_strength
        )
        ctx.shade_color_cache[key] = (hi.hex, lo.hex)
    hi_hex, lo_hex = ctx.shade_color_cache[key]
    sid = f"bs{next(ctx.bs_counter)}"
    half = w * 0.5
    mx, my = (lx1 + lx2) / 2, (ly1 + ly2) / 2
    gx1, gy1 = mx - lpx * half, my - lpy * half
    gx2, gy2 = mx + lpx * half, my + lpy * half
    svg.append(
        f'  <defs><linearGradient id="{sid}" x1="{gx1:.1f}" y1="{gy1:.1f}" '
        f'x2="{gx2:.1f}" y2="{gy2:.1f}" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0%" stop-color="{lo_hex}"/>'
        f'<stop offset="50%" stop-color="{hi_hex}"/>'
        f'<stop offset="100%" stop-color="{lo_hex}"/>'
        f"</linearGradient></defs>"
    )
    return f"url(#{sid})"


def _bond_outline_stroke(
    ctx: _PaintContext,
    svg: list[str],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    stroke_i: str,
    stroke_j: str,
) -> str:
    """Return a solid stroke colour or emit a fog-blended endpoint gradient and return its url()."""
    if not stroke_j or stroke_j == stroke_i:
        return stroke_i
    sid = f"bo{next(ctx.bs_counter)}"
    svg.append(
        f'  <defs><linearGradient id="{sid}" x1="{x1:.1f}" y1="{y1:.1f}" '
        f'x2="{x2:.1f}" y2="{y2:.1f}" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0%" stop-color="{stroke_i}"/>'
        f'<stop offset="100%" stop-color="{stroke_j}"/>'
        f"</linearGradient></defs>"
    )
    return f"url(#{sid})"


def _emit_bond_line(
    ctx: _PaintContext,
    svg: list[str],
    lx1: float,
    ly1: float,
    lx2: float,
    ly2: float,
    w: float,
    color_hex: str,
    lpx: float,
    lpy: float,
    *,
    ai: int,
    aj: int,
    z1: float,
    z2: float,
    shade: RenderConfig | None,
    op_attr: str,
    dash: str,
    by_element: bool,
    ci_hex: str,
    cj_hex: str,
    ri_vdw: float,
    rj_vdw: float,
    fi: float,
    fj: float,
    stroke_i: str,
    stroke_j: str,
    stroke_w: float,
    phase: str = "both",
) -> None:
    """Emit outline and/or fill for a single bond segment (uniform or half-bond element-colored)."""
    has_outline = bool(stroke_i) and stroke_w > 0
    use_capsule_outline = ctx.collect_capsules and phase == "both" and not dash and has_outline and w > 0
    if phase != "fill" and has_outline and not use_capsule_outline:
        stroke = _bond_outline_stroke(ctx, svg, lx1, ly1, lx2, ly2, stroke_i, stroke_j)
        ow = w + 2 * stroke_w
        line = (
            f'  <line x1="{lx1:.1f}" y1="{ly1:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
            f'stroke="{stroke}" stroke-width="{ow:.1f}" stroke-linecap="round"{dash}{op_attr}/>'
        )
        if phase == "both":
            ctx.bond_outline_layer.append(line)
        else:
            svg.append(line)
    if phase == "outline":
        return

    if not by_element:
        stroke = _shaded_stroke(ctx, svg, color_hex, lx1, ly1, lx2, ly2, w, lpx, lpy, shade)
        svg.append(
            f'  <line x1="{lx1:.1f}" y1="{ly1:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
            f'stroke="{stroke}" stroke-width="{w:.1f}" stroke-linecap="round"{dash}{op_attr}/>'
        )
    else:
        avg_fog = (fi + fj) / 2
        c1 = blend_fog(ci_hex, ctx.fog_col, avg_fog) if ctx.cfg.fog else ci_hex
        c2 = blend_fog(cj_hex, ctx.fog_col, avg_fog) if ctx.cfg.fog else cj_hex
        if c1 == c2:
            stroke = _shaded_stroke(ctx, svg, c1, lx1, ly1, lx2, ly2, w, lpx, lpy, shade)
            svg.append(
                f'  <line x1="{lx1:.1f}" y1="{ly1:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
                f'stroke="{stroke}" stroke-width="{w:.1f}" stroke-linecap="round"{dash}{op_attr}/>'
            )
        else:
            t = ri_vdw / (ri_vdw + rj_vdw) if (ri_vdw + rj_vdw) > 0 else 0.5
            if dash:
                # Preserve dash continuity with a single hard-stop gradient line.
                sid = f"be{next(ctx.bs_counter)}"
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
                s1 = _shaded_stroke(ctx, svg, c1, lx1, ly1, xm, ym, w, lpx, lpy, shade)
                svg.append(
                    f'  <line x1="{lx1:.1f}" y1="{ly1:.1f}" x2="{xm:.1f}" y2="{ym:.1f}" '
                    f'stroke="{s1}" stroke-width="{w:.1f}" stroke-linecap="round"{dash}{op_attr}/>'
                )
                s2 = _shaded_stroke(ctx, svg, c2, xm, ym, lx2, ly2, w, lpx, lpy, shade)
                svg.append(
                    f'  <line x1="{xm:.1f}" y1="{ym:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
                    f'stroke="{s2}" stroke-width="{w:.1f}" stroke-linecap="round"{dash}{op_attr}/>'
                )

    if ctx.collect_capsules and not dash and w > 0:
        ctx.bond_capsules.append(
            _BondCapsule(
                ai=ai,
                aj=aj,
                x1=lx1,
                y1=ly1,
                x2=lx2,
                y2=ly2,
                z1=z1,
                z2=z2,
                r_fill=0.5 * w,
                stroke_w=stroke_w if has_outline else 0.0,
                stroke_i=stroke_i if use_capsule_outline else "",
                stroke_j=stroke_j if use_capsule_outline else "",
                op_attr=op_attr,
                opaque=not op_attr,
                needs_outline=use_capsule_outline,
                band=ctx.capsule_band,
            )
        )


def _paint_bond(
    ctx: _PaintContext,
    svg: list[str],
    ai: int,
    aj: int,
    attrs: BondAppearance,
    geometry: tuple[float, float, float, float, float, float] | None,
    *,
    phase: str = "both",
) -> None:
    """Paint one resolved bond edge (skeletal, dashed/dotted, aromatic, or solid)."""
    bo, style, opacity = attrs.order, attrs.style, attrs.opacity
    bcfg = attrs.config
    color_override = attrs.color
    bw = attrs.width * ctx.scale_ratio
    gap = bcfg.bond_gap * bw
    bond_color = color_override if color_override is not None else bcfg.bond_color
    stroke_color = attrs.outline_color
    stroke_width = attrs.outline_width * ctx.scale_ratio
    scfg = bcfg if bcfg.bond_gradient else None

    if bcfg.skeletal_style:
        skeletal_bond_svg(
            svg,
            ai,
            aj,
            bo,
            style,
            opacity,
            pos=ctx.pos,
            symbols=ctx.symbols,
            radii=ctx.radii,
            bw=bw,
            gap=gap,
            fs_label=ctx.fs_label,
            scale=ctx.scale,
            cx=ctx.cx,
            cy=ctx.cy,
            canvas_w=ctx.canvas_w,
            canvas_h=ctx.canvas_h,
            fog_f=ctx.fog_f,
            fog_col=ctx.fog_col,
            fog_enabled=ctx.cfg.fog,
            bond_color=bond_color,
            color_override=color_override,
            aromatic_rings=ctx.aromatic_rings,
        )
        return

    if geometry is None:
        return
    x1, y1, x2, y2, px, py = geometry

    by_element = color_override is None
    ci_hex = ctx.bond_endpoint_hex[ai] if by_element else ""
    cj_hex = ctx.bond_endpoint_hex[aj] if by_element else ""
    color = ""
    if not by_element:
        color = color_override if color_override is not None else bond_color
        if ctx.cfg.fog:
            color = blend_fog(color, ctx.fog_col, (ctx.fog_f[ai] + ctx.fog_f[aj]) / 2)

    op_attr = f' opacity="{opacity:.2f}"' if opacity < 1.0 else ""
    fi, fj = ctx.fog_f[ai], ctx.fog_f[aj]
    si = blend_fog(stroke_color, ctx.fog_col, fi) if stroke_color and ctx.cfg.fog else stroke_color
    sj = blend_fog(stroke_color, ctx.fog_col, fj) if stroke_color and ctx.cfg.fog else stroke_color

    segments: list[tuple[float, float, float, float, float, RenderConfig | None, str]] = []
    if style == BondStyle.DASHED:
        dm, gm = bcfg.ts_dash
        dash = f' stroke-dasharray="{bw * dm:.1f},{bw * gm:.1f}"'
        segments.append((x1, y1, x2, y2, bw * bcfg.ts_width, None, dash))
    elif style == BondStyle.DOTTED:
        dm, gm = bcfg.nci_dash
        dash = f' stroke-dasharray="{bw * dm:.1f},{bw * gm:.1f}"'
        segments.append((x1, y1, x2, y2, bw * bcfg.nci_width, None, dash))
    elif 1.3 < bo < 1.7:
        side = ring_side(
            ctx.pos,
            ai,
            aj,
            ctx.aromatic_rings,
            x1,
            y1,
            x2,
            y2,
            px,
            py,
            ctx.scale,
            ctx.cx,
            ctx.cy,
            ctx.canvas_w,
            ctx.canvas_h,
        )
        w = bw * 0.7
        for ib in (-1, 1):
            ox, oy = px * ib * gap, py * ib * gap
            dash = f' stroke-dasharray="{w * 1.0:.1f},{w * 2.0:.1f}"' if ib == side else ""
            segments.append((x1 + ox, y1 + oy, x2 + ox, y2 + oy, w, scfg if not dash else None, dash))
    else:
        nb = max(1, round(bo))
        w = bw if nb == 1 else bw * 0.7
        for ib in range(-nb + 1, nb, 2):
            ox, oy = px * ib * gap, py * ib * gap
            segments.append((x1 + ox, y1 + oy, x2 + ox, y2 + oy, w, scfg, ""))

    z1 = z2 = 0.0
    if ctx.collect_capsules and phase != "outline":
        dx = float(ctx.pos[aj, 0] - ctx.pos[ai, 0])
        dy = float(ctx.pos[aj, 1] - ctx.pos[ai, 1])
        dz = float(ctx.pos[aj, 2] - ctx.pos[ai, 2])
        rlen = math.sqrt(dx * dx + dy * dy + dz * dz)
        uz = dz / rlen if rlen > 1e-6 else 0.0
        z1 = float(ctx.pos[ai, 2]) + uz * float(ctx.radii[ai]) * 0.9
        z2 = float(ctx.pos[aj, 2]) - uz * float(ctx.radii[aj]) * 0.9

    for lx1, ly1, lx2, ly2, w, shade, dash in segments:
        _emit_bond_line(
            ctx,
            svg,
            lx1,
            ly1,
            lx2,
            ly2,
            w,
            color,
            px,
            py,
            ai=ai,
            aj=aj,
            z1=z1,
            z2=z2,
            shade=shade,
            op_attr=op_attr,
            dash=dash,
            by_element=by_element,
            ci_hex=ci_hex,
            cj_hex=cj_hex,
            ri_vdw=ctx.raw_vdw[ai],
            rj_vdw=ctx.raw_vdw[aj],
            fi=fi,
            fj=fj,
            stroke_i=si,
            stroke_j=sj,
            stroke_w=stroke_width,
            phase=phase,
        )


def _bbox_overlap_pairs(
    ax0: np.ndarray,
    ax1: np.ndarray,
    ay0: np.ndarray,
    ay1: np.ndarray,
    bx0: np.ndarray,
    bx1: np.ndarray,
    by0: np.ndarray,
    by1: np.ndarray,
    *,
    a_indices: np.ndarray | None = None,
    exclude_self: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return overlapping 2D bounding-box index pairs ``(ia, ib)`` via sweep-and-prune."""
    if len(ax0) == 0 or len(bx0) == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    order = np.argsort(bx0)
    sx0, sx1, sy0, sy1 = bx0[order], bx1[order], by0[order], by1[order]
    max_bw = float(np.max(sx1 - sx0))
    lo_idx = np.searchsorted(sx0, ax0 - max_bw, side="left")
    hi_idx = np.searchsorted(sx0, ax1, side="right")
    ias: list[np.ndarray] = []
    ibs: list[np.ndarray] = []
    for pos_i in range(len(ax0)):
        lo, hi = int(lo_idx[pos_i]), int(hi_idx[pos_i])
        if hi <= lo:
            continue
        hits = np.flatnonzero((sx1[lo:hi] >= ax0[pos_i]) & (sy1[lo:hi] >= ay0[pos_i]) & (sy0[lo:hi] <= ay1[pos_i]))
        if len(hits) == 0:
            continue
        ia_val = int(a_indices[pos_i]) if a_indices is not None else pos_i
        jb = order[lo + hits]
        if exclude_self:
            jb = jb[jb != ia_val]
            if len(jb) == 0:
                continue
        ias.append(np.full(len(jb), ia_val, dtype=int))
        ibs.append(jb)
    if not ias:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    return np.concatenate(ias), np.concatenate(ibs)


def _clip_linear_range(
    lo: np.ndarray,
    hi: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    low: np.ndarray | float,
    high: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect ``[lo, hi]`` with ``{s : low <= a + b * s <= high}``."""
    eps = 1e-12
    pos = b > eps
    zero = np.abs(b) <= eps
    safe_b = np.where(zero, 1.0, b)
    s_low = (low - a) / safe_b
    s_high = (high - a) / safe_b
    s1 = np.where(pos, s_low, s_high)
    s2 = np.where(pos, s_high, s_low)
    ok_zero = (a >= low) & (a <= high)
    return (
        np.where(zero, np.where(ok_zero, lo, 1.0), np.maximum(lo, s1)),
        np.where(zero, np.where(ok_zero, hi, 0.0), np.minimum(hi, s2)),
    )


def _clip_lower_bound(
    lo: np.ndarray,
    hi: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    low: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect ``[lo, hi]`` with ``{s : a + b * s >= low}``."""
    eps = 1e-12
    pos = b > eps
    neg = b < -eps
    zero = ~(pos | neg)
    s0 = (low - a) / np.where(zero, 1.0, b)
    return (
        np.where(pos, np.maximum(lo, s0), np.where(zero & (a < low), 1.0, lo)),
        np.where(neg, np.minimum(hi, s0), np.where(zero & (a < low), 0.0, hi)),
    )


def _subtract_intervals(
    occluded: list[tuple[float, float]],
    start: float,
    end: float,
    min_gap: float = 1e-6,
) -> list[tuple[float, float]]:
    """Return maximal sub-intervals of ``[start, end]`` not covered by ``occluded``."""
    if not occluded:
        return [(start, end)]
    occluded.sort()
    vis: list[tuple[float, float]] = []
    cur = start
    for a, b in occluded:
        if a > cur + min_gap:
            vis.append((cur, min(a, end)))
        if b > cur:
            cur = b
            if cur >= end - min_gap:
                break
    if end > cur + min_gap:
        vis.append((cur, end))
    return vis


def _cos_range_intervals(psi: float, a: float, b: float) -> list[tuple[float, float]]:
    """Return exact intervals in ``[0, pi]`` satisfying ``a <= cos(theta - psi) <= b``."""
    if a > 1.0 or b < -1.0 or a > b:
        return []
    if a <= -1.0 and b >= 1.0:
        return [(0.0, math.pi)]
    aa = math.acos(max(-1.0, min(1.0, a)))
    ab = math.acos(max(-1.0, min(1.0, b)))
    if ab >= aa:
        return []
    raw = [(-aa, aa)] if ab <= 1e-12 else [(-aa, -ab), (ab, aa)]
    two_pi = 2.0 * math.pi
    out: list[tuple[float, float]] = []
    for u, v in raw:
        lo_s, hi_s = u + psi, v + psi
        for shift in (-two_pi, 0.0, two_pi):
            x0 = max(0.0, lo_s + shift)
            x1 = min(math.pi, hi_s + shift)
            if x1 > x0 + 1e-12:
                out.append((x0, x1))
    return out


def _append_valid_intervals(
    target: list[list[tuple[float, float]]],
    owners: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> None:
    """Append all non-empty ``(lo, hi)`` intervals into per-owner bucket lists."""
    valid = np.flatnonzero(hi > lo + 1e-7)
    if len(valid) == 0:
        return
    for owner, a, b in zip(owners[valid].tolist(), lo[valid].tolist(), hi[valid].tolist(), strict=True):
        target[owner].append((a, b))


def _rail_capsule_occlusions(
    target: list[list[tuple[float, float]]],
    owners: np.ndarray,
    p0: np.ndarray,
    d: np.ndarray,
    z0: np.ndarray,
    dz: np.ndarray,
    d2: np.ndarray,
    c_a: np.ndarray,
    c_b: np.ndarray,
    c_u: np.ndarray,
    c_n: np.ndarray,
    c_len: np.ndarray,
    c_r: np.ndarray,
    c_za: np.ndarray,
    c_dz: np.ndarray,
    z_thresh: np.ndarray,
) -> None:
    """Record exact analytical occlusion intervals on straight rails against candidate capsules."""
    n = len(owners)
    q0 = p0 - c_a
    w0 = np.sum(q0 * c_n, axis=-1)
    w1 = np.sum(d * c_n, axis=-1)
    inv_l = 1.0 / c_len
    t0 = np.sum(q0 * c_u, axis=-1) * inv_l
    t1 = np.sum(d * c_u, axis=-1) * inv_l

    # Oriented slab: |w(s)| <= R, 0 <= t(s) <= 1, z_k(t(s)) - z_i(s) >= z_thresh.
    lo_s, hi_s = _clip_linear_range(np.zeros(n), np.ones(n), w0, w1, -c_r, c_r)
    lo_s, hi_s = _clip_linear_range(lo_s, hi_s, t0, t1, 0.0, 1.0)
    lo_s, hi_s = _clip_lower_bound(lo_s, hi_s, c_za + t0 * c_dz - z0, t1 * c_dz - dz, z_thresh)
    _append_valid_intervals(target, owners, lo_s, hi_s)

    # End discs at A_k and B_k.
    r2 = c_r * c_r
    for q, z_end in ((q0, c_za), (p0 - c_b, c_za + c_dz)):
        qd = np.sum(q * d, axis=-1)
        disc = qd * qd - d2 * (np.sum(q * q, axis=-1) - r2)
        sq = np.sqrt(np.maximum(0.0, disc))
        lo_d = np.where(disc > 0.0, np.maximum(0.0, (-qd - sq) / d2), 1.0)
        hi_d = np.where(disc > 0.0, np.minimum(1.0, (-qd + sq) / d2), 0.0)
        lo_d, hi_d = _clip_lower_bound(lo_d, hi_d, z_end - z0, -dz, z_thresh)
        _append_valid_intervals(target, owners, lo_d, hi_d)


def _rail_sphere_occlusions(
    target: list[list[tuple[float, float]]],
    owners: np.ndarray,
    p0: np.ndarray,
    d: np.ndarray,
    z0: np.ndarray,
    dz: np.ndarray,
    d2: np.ndarray,
    s_xy: np.ndarray,
    s_z: np.ndarray,
    s_rpx: np.ndarray,
    s_rang: np.ndarray,
    s_end: np.ndarray,
    inv_scale2: float,
) -> None:
    """Record exact analytical occlusion intervals on straight rails against candidate atom spheres."""
    q = p0 - s_xy
    qd = np.sum(q * d, axis=-1)
    q2 = np.sum(q * q, axis=-1)
    disc = qd * qd - d2 * (q2 - s_rpx * s_rpx)
    sq = np.sqrt(np.maximum(0.0, disc))
    lo = np.where(disc > 0.0, np.maximum(0.0, (-qd - sq) / d2), 1.0)
    hi = np.where(disc > 0.0, np.minimum(1.0, (-qd + sq) / d2), 0.0)

    # Endpoint spheres occlude the full 2D disc; non-endpoint spheres check the 3D front hemisphere.
    _append_valid_intervals(target, owners, np.where(s_end, lo, 1.0), np.where(s_end, hi, 0.0))

    cross = np.flatnonzero((~s_end) & (hi > lo + 1e-7))
    if len(cross) == 0:
        return
    c_own = owners[cross]
    c_lo, c_hi = lo[cross], hi[cross]
    h0 = z0[cross] + 0.02 - s_z[cross]
    h1 = dz[cross]
    # Region 1: rail behind sphere center (h(s) <= 0).
    lo_b, hi_b = _clip_lower_bound(c_lo, c_hi, -h0, -h1, 0.0)
    _append_valid_intervals(target, c_own, lo_b, hi_b)
    # Region 2: rail inside 3D front hemisphere (h(s)^2 + ||q + s*d||^2 / scale^2 <= r_ang^2).
    qa = h1 * h1 + d2[cross] * inv_scale2
    qb = h0 * h1 + qd[cross] * inv_scale2
    qc = h0 * h0 + q2[cross] * inv_scale2 - s_rang[cross] ** 2
    d3 = qb * qb - qa * qc
    sq3 = np.sqrt(np.maximum(0.0, d3))
    safe_qa = np.where(qa > 1e-12, qa, 1.0)
    lo_3 = np.where(d3 > 0.0, np.maximum(c_lo, (-qb - sq3) / safe_qa), 1.0)
    hi_3 = np.where(d3 > 0.0, np.minimum(c_hi, (-qb + sq3) / safe_qa), 0.0)
    _append_valid_intervals(target, c_own, lo_3, hi_3)


def _visible_arc_intervals(
    cx: float,
    cy: float,
    zc: float,
    rp: float,
    ex_x: float,
    ex_y: float,
    ey_x: float,
    ey_y: float,
    cap_geom: list[tuple[float, float, float, float, float, float, float, float, float, float, float]],
    cap_candidates: list[tuple[int, float, float]],
    sph_candidates: list[tuple[float, float, float, float, float, bool]],
    scale: float,
) -> list[tuple[float, float]]:
    """Compute exact visible angular sub-intervals in ``[0, pi]`` for one capsule endcap semicircle."""
    occ: list[tuple[float, float]] = []

    def _add_disc(dx: float, dy: float, r_occ: float) -> bool:
        d = math.hypot(dx, dy)
        if d >= rp + r_occ:
            return False
        if d + rp <= r_occ:
            return True
        if d <= 1e-9:
            return False
        psi = math.atan2(dx * ey_x + dy * ey_y, dx * ex_x + dy * ex_y)
        a_cos = (rp * rp + d * d - r_occ * r_occ) / (2.0 * rp * d)
        occ.extend(_cos_range_intervals(psi, a_cos, 1.0))
        return False

    for sx, sy, sz, s_rpx, s_rang, is_end in sph_candidates:
        if is_end:
            r_eff = s_rpx
        else:
            h = zc + 0.02 - sz
            if h >= s_rang:
                continue
            r_eff = s_rpx if h <= 0.0 else min(s_rpx, scale * math.sqrt(max(0.0, s_rang * s_rang - h * h)))
        if _add_disc(sx - cx, sy - cy, r_eff):
            return []

    for k_cap, c_r, z_th in cap_candidates:
        ax, ay, bx, by, ux, uy, nx, ny, clen, c_za, c_dz = cap_geom[k_cap]
        if c_za - zc >= z_th and _add_disc(ax - cx, ay - cy, c_r):
            return []
        if c_za + c_dz - zc >= z_th and _add_disc(bx - cx, by - cy, c_r):
            return []
        # Depth-restricted axial range [t0, t1] subset of [0, 1].
        t0, t1 = 0.0, 1.0
        if abs(c_dz) <= 1e-12:
            if c_za - zc < z_th:
                continue
        elif c_dz > 0.0:
            t0 = max(0.0, (zc + z_th - c_za) / c_dz)
        else:
            t1 = min(1.0, (zc + z_th - c_za) / c_dz)
        if t1 <= t0 + 1e-12:
            continue
        dx_a, dy_a = cx - ax, cy - ay
        dn = dx_a * nx + dy_a * ny
        if abs(dn) >= c_r + rp:
            continue
        du = dx_a * ux + dy_a * uy
        u_lo, u_hi = t0 * clen, t1 * clen
        if du + rp <= u_lo or du - rp >= u_hi:
            continue
        psi_n = math.atan2(nx * ey_x + ny * ey_y, nx * ex_x + ny * ex_y)
        n_ivs = _cos_range_intervals(psi_n, (-c_r - dn) / rp, (c_r - dn) / rp)
        if not n_ivs:
            continue
        psi_u = math.atan2(ux * ey_x + uy * ey_y, ux * ex_x + uy * ex_y)
        u_ivs = _cos_range_intervals(psi_u, (u_lo - du) / rp, (u_hi - du) / rp)
        for na, nb in n_ivs:
            for ua, ub in u_ivs:
                lo_i = max(na, ua)
                hi_i = min(nb, ub)
                if hi_i > lo_i + 1e-9:
                    occ.append((lo_i, hi_i))

    return _subtract_intervals(occ, 0.0, math.pi, min_gap=1e-4)


def _capsule_path_d(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    ux: float,
    uy: float,
    nx: float,
    ny: float,
    length: float,
    rp: float,
    l_vis: list[tuple[float, float]],
    b_vis: list[tuple[float, float]],
    r_vis: list[tuple[float, float]],
    a_vis: list[tuple[float, float]],
) -> str:
    """Assemble contiguous visible rail and circular-arc primitives into one SVG path string."""
    vx, vy = bx - ax, by - ay
    # Pieces along cyclic boundary: L rail (A->B), B arc (L->R), R rail (B->A), A arc (R->L).
    pieces: list[tuple[float, float, float, float, str, float]] = []
    for s0, s1 in l_vis:
        x0, y0 = ax + rp * nx + s0 * vx, ay + rp * ny + s0 * vy
        x1, y1 = ax + rp * nx + s1 * vx, ay + rp * ny + s1 * vy
        pieces.append((x0, y0, x1, y1, f"L {x1:.1f},{y1:.1f}", (s1 - s0) * length))
    for th0, th1 in b_vis:
        c0, s0 = math.cos(th0), math.sin(th0)
        c1, s1 = math.cos(th1), math.sin(th1)
        x0, y0 = bx + rp * (c0 * nx + s0 * ux), by + rp * (c0 * ny + s0 * uy)
        x1, y1 = bx + rp * (c1 * nx + s1 * ux), by + rp * (c1 * ny + s1 * uy)
        pieces.append((x0, y0, x1, y1, f"A {rp:.2f},{rp:.2f} 0 0,0 {x1:.1f},{y1:.1f}", (th1 - th0) * rp))
    for s0, s1 in reversed(r_vis):
        x0, y0 = ax - rp * nx + s1 * vx, ay - rp * ny + s1 * vy
        x1, y1 = ax - rp * nx + s0 * vx, ay - rp * ny + s0 * vy
        pieces.append((x0, y0, x1, y1, f"L {x1:.1f},{y1:.1f}", (s1 - s0) * length))
    for th0, th1 in a_vis:
        c0, s0 = math.cos(th0), math.sin(th0)
        c1, s1 = math.cos(th1), math.sin(th1)
        x0, y0 = ax - rp * (c0 * nx + s0 * ux), ay - rp * (c0 * ny + s0 * uy)
        x1, y1 = ax - rp * (c1 * nx + s1 * ux), ay - rp * (c1 * ny + s1 * uy)
        pieces.append((x0, y0, x1, y1, f"A {rp:.2f},{rp:.2f} 0 0,0 {x1:.1f},{y1:.1f}", (th1 - th0) * rp))
    if not pieces:
        return ""

    # Chain contiguous pieces into minimal subpaths; merge wrap-around seam if cyclic loop is unbroken.
    chains: list[list[tuple[float, float, float, float, str, float]]] = []
    for p in pieces:
        if chains and math.hypot(p[0] - chains[-1][-1][2], p[1] - chains[-1][-1][3]) <= 0.15:
            chains[-1].append(p)
        else:
            chains.append([p])
    if len(chains) > 1 and math.hypot(chains[0][0][0] - chains[-1][-1][2], chains[0][0][1] - chains[-1][-1][3]) <= 0.15:
        chains[-1].extend(chains[0])
        chains.pop(0)

    d_parts: list[str] = []
    for ch in chains:
        if sum(p[5] for p in ch) < 0.8:
            continue
        closed = len(ch) >= 2 and math.hypot(ch[0][0] - ch[-1][2], ch[0][1] - ch[-1][3]) <= 0.15
        cmds = " ".join(p[4] for p in ch)
        d_parts.append(f"M {ch[0][0]:.1f},{ch[0][1]:.1f} {cmds}" + (" Z" if closed else ""))
    return " ".join(d_parts)


def _render_tube_visibility_outlines(
    ctx: _PaintContext,
    svg: list[str],
    hidden: set[int],
    band_slots: list[int],
) -> None:
    """Compute analytical 2D visible outlines for tube bonds and splice them per depth band."""
    capsules = ctx.bond_capsules
    out_idx = np.array([i for i, cap in enumerate(capsules) if cap.needs_outline], dtype=int)
    if len(out_idx) == 0:
        return

    n_cap = len(capsules)
    pt_a = np.array([[c.x1, c.y1] for c in capsules], dtype=float)
    pt_b = np.array([[c.x2, c.y2] for c in capsules], dtype=float)
    z_a = np.array([c.z1 for c in capsules], dtype=float)
    z_b = np.array([c.z2 for c in capsules], dtype=float)
    ai_arr = np.array([c.ai for c in capsules], dtype=int)
    aj_arr = np.array([c.aj for c in capsules], dtype=int)
    r_fill = np.array([c.r_fill for c in capsules], dtype=float)
    sw_arr = np.array([c.stroke_w for c in capsules], dtype=float)
    opaque_arr = np.array([c.opaque for c in capsules], dtype=bool)
    r_path = r_fill + 0.5 * sw_arr

    vec = pt_b - pt_a
    lengths = np.linalg.norm(vec, axis=1)
    len_safe = np.where(lengths > 1e-6, lengths, 1.0)
    unit = vec / len_safe[:, None]
    nrm = np.stack([-unit[:, 1], unit[:, 0]], axis=-1)
    len2 = len_safe * len_safe

    # Conservative per-capsule bounding boxes for sweep-and-prune candidate discovery.
    max_sw_out = float(np.max(sw_arr[out_idx]))
    q_pad = r_path[out_idx] + 0.5 * sw_arr[out_idx] + 1.0
    q_x0 = np.minimum(pt_a[out_idx, 0], pt_b[out_idx, 0]) - q_pad
    q_x1 = np.maximum(pt_a[out_idx, 0], pt_b[out_idx, 0]) + q_pad
    q_y0 = np.minimum(pt_a[out_idx, 1], pt_b[out_idx, 1]) - q_pad
    q_y1 = np.maximum(pt_a[out_idx, 1], pt_b[out_idx, 1]) + q_pad

    o_pad = r_fill + sw_arr + 0.5 * max_sw_out + 1.0
    o_x0 = np.minimum(pt_a[:, 0], pt_b[:, 0]) - o_pad
    o_x1 = np.maximum(pt_a[:, 0], pt_b[:, 0]) + o_pad
    o_y0 = np.minimum(pt_a[:, 1], pt_b[:, 1]) - o_pad
    o_y1 = np.maximum(pt_a[:, 1], pt_b[:, 1]) + o_pad

    # Visible atom spheres, including unbonded marker glyphs resolved via _atom_glyph.
    atom_ids: list[int] = []
    atom_r_ang: list[float] = []
    atom_sw_px: list[float] = []
    for m in range(len(ctx.radii)):
        if m in hidden or ctx.atoms[m].style.skeletal_style:
            continue
        glyph_r, glyph_sw, _, _ = _atom_glyph(
            ctx.graph.nodes[m],
            ctx.cfg,
            ctx.ref_scale,
            has_solid_bond=m in ctx.has_solid_bond,
            interlocked=ctx.cfg.atom_interlocking,
        )
        if glyph_r > 0.0:
            atom_ids.append(m)
            atom_r_ang.append(glyph_r)
            atom_sw_px.append(glyph_sw * ctx.scale_ratio)

    a_idx = np.array(atom_ids, dtype=int)
    a_xy = np.stack([ctx.px[a_idx], ctx.py[a_idx]], axis=-1) if len(a_idx) else np.empty((0, 2), dtype=float)
    a_z = ctx.pos[a_idx, 2].astype(float) if len(a_idx) else np.empty(0, dtype=float)
    a_rang = np.array(atom_r_ang, dtype=float)
    a_rpx = a_rang * ctx.scale
    a_sw = np.array(atom_sw_px, dtype=float)
    a_opaque = np.array([ctx.atoms[m].opacity >= 0.99 for m in atom_ids], dtype=bool)
    inv_scale = 1.0 / ctx.scale if ctx.scale > 0 else 0.0
    inv_scale2 = inv_scale * inv_scale

    # 1. Discover overlapping (outlined bond i, candidate occluder bond k) pairs and prune early.
    pi, pk = _bbox_overlap_pairs(q_x0, q_x1, q_y0, q_y1, o_x0, o_x1, o_y0, o_y1, a_indices=out_idx, exclude_self=True)
    l_occ: list[list[tuple[float, float]]] = [[] for _ in range(n_cap)]
    r_occ: list[list[tuple[float, float]]] = [[] for _ in range(n_cap)]
    arc_a_caps: list[list[tuple[int, float, float]]] = [[] for _ in range(n_cap)]
    arc_b_caps: list[list[tuple[int, float, float]]] = [[] for _ in range(n_cap)]

    # Pre-extract per-capsule Python float tuples once (O(M) instead of O(pairs)).
    cap_geom = [
        (ax, ay, bx, by, ux, uy, nx, ny, clen, za, zb - za)
        for ax, ay, bx, by, ux, uy, nx, ny, clen, za, zb in zip(
            pt_a[:, 0].tolist(),
            pt_a[:, 1].tolist(),
            pt_b[:, 0].tolist(),
            pt_b[:, 1].tolist(),
            unit[:, 0].tolist(),
            unit[:, 1].tolist(),
            nrm[:, 0].tolist(),
            nrm[:, 1].tolist(),
            len_safe.tolist(),
            z_a.tolist(),
            z_b.tolist(),
            strict=True,
        )
    ]

    if len(pi) > 0:
        same_a = ai_arr[pk] == ai_arr[pi]
        same_b = aj_arr[pk] == aj_arr[pi]
        cross_ab = (ai_arr[pk] == aj_arr[pi]) | (aj_arr[pk] == ai_arr[pi])
        is_adj = same_a | same_b | cross_ab
        keep = is_adj | opaque_arr[pk]
        # Cosine of the 2D angle between outgoing directions at the shared vertex (>0.7 = acutely folded <45°).
        dot_uk = np.sum(unit[pi] * unit[pk], axis=-1)
        adj_dot = np.where(same_a | same_b, dot_uk, -dot_uk)
        folded_adj = is_adj & (adj_dot > 0.7)
        # Normal bonded joints (>45° in 2D) merge seamlessly regardless of tilt; acutely folded rims
        # keep the foreground bond's outer silhouette once it clears the receding bond's depth.
        z_max_k = np.maximum(z_a[pk], z_b[pk])
        z_min_i = np.minimum(z_a[pi], z_b[pi])
        z_th_all = np.where(
            is_adj,
            np.where(folded_adj, -1.5 * r_fill[pk] * inv_scale, -1e9),
            np.where(pk > pi, -0.02, 0.02),
        )
        keep &= (z_max_k - z_min_i) >= z_th_all
        pi, pk, is_adj, z_th = pi[keep], pk[keep], is_adj[keep], z_th_all[keep]

        if len(pi) > 0:
            # Adjacent joints seal 120° elbows; non-adjacent crossings kiss foreground border without overdraw.
            c_r = np.where(
                is_adj,
                np.maximum(0.25, r_fill[pk] + 0.5 * np.maximum(sw_arr[pi], sw_arr[pk]) - 0.05),
                np.maximum(0.25, r_fill[pk] + sw_arr[pk] + 0.5 * sw_arr[pi] - 0.10),
            )
            d_i = vec[pi]
            d2_i = len2[pi]
            dz_i = z_b[pi] - z_a[pi]
            dz_k = z_b[pk] - z_a[pk]
            off_n = r_path[pi, None] * nrm[pi]
            for sign, rail_target in ((1.0, l_occ), (-1.0, r_occ)):
                _rail_capsule_occlusions(
                    rail_target,
                    pi,
                    pt_a[pi] + sign * off_n,
                    d_i,
                    z_a[pi],
                    dz_i,
                    d2_i,
                    pt_a[pk],
                    pt_b[pk],
                    unit[pk],
                    nrm[pk],
                    len_safe[pk],
                    c_r,
                    z_a[pk],
                    dz_k,
                    z_th,
                )
            # Only attach candidates whose bounding box actually touches each endcap circle.
            pad_k = c_r + r_path[pi]
            kx0 = np.minimum(pt_a[pk, 0], pt_b[pk, 0]) - pad_k
            kx1 = np.maximum(pt_a[pk, 0], pt_b[pk, 0]) + pad_k
            ky0 = np.minimum(pt_a[pk, 1], pt_b[pk, 1]) - pad_k
            ky1 = np.maximum(pt_a[pk, 1], pt_b[pk, 1]) + pad_k
            z_max_kept = np.maximum(z_a[pk], z_b[pk])
            for end_pt, end_z, arc_target in ((pt_a, z_a, arc_a_caps), (pt_b, z_b, arc_b_caps)):
                hits = np.flatnonzero(
                    (end_pt[pi, 0] >= kx0)
                    & (end_pt[pi, 0] <= kx1)
                    & (end_pt[pi, 1] >= ky0)
                    & (end_pt[pi, 1] <= ky1)
                    & ((z_max_kept - end_z[pi]) >= z_th)
                )
                for i_cap, k_cap, cr_v, zt_v in zip(
                    pi[hits].tolist(), pk[hits].tolist(), c_r[hits].tolist(), z_th[hits].tolist(), strict=True
                ):
                    arc_target[i_cap].append((k_cap, cr_v, zt_v))

    # 2. Discover overlapping (outlined bond i, candidate atom sphere m) pairs.
    arc_a_sphs: list[list[tuple[float, float, float, float, float, bool]]] = [[] for _ in range(n_cap)]
    arc_b_sphs: list[list[tuple[float, float, float, float, float, bool]]] = [[] for _ in range(n_cap)]
    if len(a_idx) > 0:
        s_pad = a_rpx + 0.5 * a_sw + 0.5 * max_sw_out + 1.0
        si, sm = _bbox_overlap_pairs(
            q_x0,
            q_x1,
            q_y0,
            q_y1,
            a_xy[:, 0] - s_pad,
            a_xy[:, 0] + s_pad,
            a_xy[:, 1] - s_pad,
            a_xy[:, 1] + s_pad,
            a_indices=out_idx,
        )
        if len(si) > 0:
            s_end = (a_idx[sm] == ai_arr[si]) | (a_idx[sm] == aj_arr[si])
            s_keep = s_end | (a_opaque[sm] & (a_z[sm] + a_rang[sm] > np.minimum(z_a[si], z_b[si]) + 0.02))
            si, sm, s_end = si[s_keep], sm[s_keep], s_end[s_keep]
            if len(si) > 0:
                s_r = np.where(
                    s_end,
                    np.maximum(0.25, a_rpx[sm] + 0.5 * sw_arr[si] - 0.25 * a_sw[sm]),
                    np.maximum(0.25, a_rpx[sm] + 0.5 * a_sw[sm] + 0.5 * sw_arr[si] - 0.10),
                )
                d_s = vec[si]
                d2_s = len2[si]
                dz_s = z_b[si] - z_a[si]
                off_ns = r_path[si, None] * nrm[si]
                for sign, rail_target in ((1.0, l_occ), (-1.0, r_occ)):
                    _rail_sphere_occlusions(
                        rail_target,
                        si,
                        pt_a[si] + sign * off_ns,
                        d_s,
                        z_a[si],
                        dz_s,
                        d2_s,
                        a_xy[sm],
                        a_z[sm],
                        s_r,
                        a_rang[sm],
                        s_end,
                        inv_scale2,
                    )
                sr_sum = s_r + r_path[si]
                for end_pt, arc_target in ((pt_a, arc_a_sphs), (pt_b, arc_b_sphs)):
                    sh = np.flatnonzero(
                        (np.abs(end_pt[si, 0] - a_xy[sm, 0]) <= sr_sum)
                        & (np.abs(end_pt[si, 1] - a_xy[sm, 1]) <= sr_sum)
                    )
                    for i_cap, sx, sy, sz, sr_v, srang_v, end_v in zip(
                        si[sh].tolist(),
                        a_xy[sm[sh], 0].tolist(),
                        a_xy[sm[sh], 1].tolist(),
                        a_z[sm[sh]].tolist(),
                        s_r[sh].tolist(),
                        a_rang[sm[sh]].tolist(),
                        s_end[sh].tolist(),
                        strict=True,
                    ):
                        arc_target[i_cap].append((sx, sy, sz, sr_v, srang_v, end_v))

    # 3. Build visible outline paths and splice into each bond's painter depth slot in one O(N) pass.
    insertions: dict[int, list[str]] = {}
    for i in out_idx.tolist():
        cap = capsules[i]
        ax, ay, bx, by, ux, uy, nx, ny, clen, za, dz = cap_geom[i]
        rp = float(r_path[i])

        l_vis = _subtract_intervals(l_occ[i], 0.0, 1.0)
        r_vis = _subtract_intervals(r_occ[i], 0.0, 1.0)
        b_vis = _visible_arc_intervals(
            bx, by, za + dz, rp, nx, ny, ux, uy, cap_geom, arc_b_caps[i], arc_b_sphs[i], ctx.scale
        )
        a_vis = _visible_arc_intervals(
            ax, ay, za, rp, -nx, -ny, -ux, -uy, cap_geom, arc_a_caps[i], arc_a_sphs[i], ctx.scale
        )
        d_str = _capsule_path_d(ax, ay, bx, by, ux, uy, nx, ny, clen, rp, l_vis, b_vis, r_vis, a_vis)
        if not d_str:
            continue

        bucket = insertions.setdefault(band_slots[cap.band], [])
        stroke = _bond_outline_stroke(ctx, bucket, cap.x1, cap.y1, cap.x2, cap.y2, cap.stroke_i, cap.stroke_j)
        bucket.append(
            f'  <path d="{d_str}" fill="none" stroke="{stroke}" '
            f'stroke-width="{cap.stroke_w:.1f}" stroke-linecap="round" stroke-linejoin="round"{cap.op_attr}/>'
        )

    if not insertions:
        return
    rebuilt: list[str] = []
    prev = 0
    for slot in sorted(insertions):
        rebuilt.extend(svg[prev:slot])
        rebuilt.extend(insertions[slot])
        prev = slot
    rebuilt.extend(svg[prev:])
    svg[:] = rebuilt


def _schedule_bonds(
    ctx: _PaintContext,
    bonds: list[tuple[int, int, BondAppearance]],
    z_rank: np.ndarray,
    hidden: set[int],
) -> dict[int, list[tuple[int, BondAppearance, tuple[float, float, float, float, float, float] | None, str]]]:
    """Project bond endpoints once and schedule each edge at its deeper atom."""
    schedule: dict[
        int, list[tuple[int, BondAppearance, tuple[float, float, float, float, float, float] | None, str]]
    ] = {}
    if not bonds:
        return schedule

    bi = np.array([i for i, _, _ in bonds])
    bj = np.array([j for _, j, _ in bonds])
    rij = ctx.pos[bj] - ctx.pos[bi]
    dist = np.sqrt((rij * rij).sum(axis=1))
    valid = dist > 1e-6
    unit = np.zeros_like(rij)
    unit[valid] = rij[valid] / dist[valid, None]
    start = ctx.pos[bi] + unit * (ctx.radii[bi] * 0.9)[:, None]
    end = ctx.pos[bj] - unit * (ctx.radii[bj] * 0.9)[:, None]
    valid &= ((end - start) * unit).sum(axis=1) > 0

    sx = ctx.canvas_w / 2 + ctx.scale * (start[:, 0] - ctx.cx)
    sy = ctx.canvas_h / 2 - ctx.scale * (start[:, 1] - ctx.cy)
    ex = ctx.canvas_w / 2 + ctx.scale * (end[:, 0] - ctx.cx)
    ey = ctx.canvas_h / 2 - ctx.scale * (end[:, 1] - ctx.cy)
    ddx, ddy = ex - sx, ey - sy
    ln = np.sqrt(ddx * ddx + ddy * ddy)
    valid &= ln >= 1
    ppx = np.zeros_like(ln)
    ppy = np.zeros_like(ln)
    ppx[valid] = -ddy[valid] / ln[valid]
    ppy[valid] = ddx[valid] / ln[valid]

    for k, (first, second, attrs) in enumerate(bonds):
        if first == second or first in hidden or second in hidden or attrs.opacity < 0.01:
            continue
        geom = (
            (float(sx[k]), float(sy[k]), float(ex[k]), float(ey[k]), float(ppx[k]), float(ppy[k])) if valid[k] else None
        )
        back, front = first, second
        if z_rank[first] > z_rank[second]:
            back, front = second, first
            if geom is not None:
                x1, y1, x2, y2, px, py = geom
                geom = (x2, y2, x1, y1, -px, -py)
        fill_phase = (
            "fill"
            if not attrs.config.skeletal_style and ctx.atoms[first].atom_scale > 0 and ctx.atoms[second].atom_scale > 0
            else "both"
        )
        schedule.setdefault(back, []).append((front, attrs, geom, fill_phase))

    for outgoing in schedule.values():
        outgoing.sort(key=lambda bond: z_rank[bond[0]])
    return schedule


def _paint_atom(
    ctx: _PaintContext,
    svg: list[str],
    ai: int,
    atom_polys: list[np.ndarray | None] | None,
    deferred_atom_layers: list[str],
) -> None:
    """Paint one atom glyph (skeletal label or sphere/polygon + glow + optional index label)."""
    cfg = ctx.cfg
    acfg = ctx.atoms[ai].style
    is_image = ctx.is_image[ai]
    xi, yi = ctx.px[ai], ctx.py[ai]

    if acfg.skeletal_style:
        if not is_image:
            skeletal_atom_svg(
                svg,
                ai,
                xi,
                yi,
                symbols=ctx.symbols,
                colors=ctx.colors,
                fs_label=ctx.fs_label,
                fog_enabled=cfg.fog,
                fog_col=ctx.fog_col,
                fog_f=ctx.fog_f,
                label_color_override=acfg.skeletal_label_color,
            )
        return

    atom_layer_start = len(svg)
    atom_op = ctx.atoms[ai].opacity
    op_attr = f' opacity="{atom_op:.2f}"' if atom_op < 1.0 else ""
    dof_attr = f' filter="url(#dof{ctx.dof_buckets[ai]})"' if cfg.dof else ""
    poly_xy = atom_polys[ai] if atom_polys is not None else None
    glyph_radius, glyph_stroke, stroke_atom, grad_ai = _atom_glyph(
        ctx.graph.nodes[ai],
        cfg,
        ctx.ref_scale,
        has_solid_bond=ai in ctx.has_solid_bond,
        interlocked=poly_xy is not None,
    )
    r_px, sw_ai = glyph_radius * ctx.scale, glyph_stroke * ctx.scale_ratio

    pxs: np.ndarray | None = None
    pys: np.ndarray | None = None
    if poly_xy is not None:
        pxs = ctx.canvas_w / 2 + ctx.scale * (poly_xy[:, 0] - ctx.cx)
        pys = ctx.canvas_h / 2 - ctx.scale * (poly_xy[:, 1] - ctx.cy)
        pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(pxs, pys, strict=True))
        shape_geom = f'<polygon points="{pts_str}"'
    else:
        shape_geom = f'<circle cx="{xi:.1f}" cy="{yi:.1f}" r="{r_px:.1f}"'

    if ai in ctx.glow_indices:
        glow_fill = ctx.colors[ai].blend(WHITE, acfg.atom_wash).hex if acfg.atom_wash > 0 else ctx.color_hex[ai]
        if cfg.fog:
            glow_fill = blend_fog(glow_fill, ctx.fog_col, ctx.fog_f[ai])
        svg.append(
            f'  <circle cx="{xi:.1f}" cy="{yi:.1f}" r="{r_px:.1f}" fill="{glow_fill}" filter="url(#glow)"{op_attr}/>'
        )

    if grad_ai and acfg.gradient == "bands" and pxs is not None and pys is not None:
        fs_atom = blend_fog(stroke_atom, ctx.fog_col, ctx.fog_f[ai]) if cfg.fog else stroke_atom
        svg.append(
            "  "
            + _banded_polygon_svg(
                np.column_stack((pxs, pys)),
                r_px,
                get_band_colors(ctx.colors[ai], acfg, acfg.atom_gradient_strength),
                stroke_attr=f' stroke="{fs_atom}" stroke-width="{sw_ai:.1f}"' if sw_ai > 0 else "",
                group_attr=op_attr + dof_attr,
                fog_color=ctx.fog_col if cfg.fog else None,
                fog_factor=ctx.fog_f[ai] if cfg.fog else 0.0,
            )
        )
    elif grad_ai:
        if poly_xy is not None or not acfg.gradient:
            stops = _sphere_gradient_stops(
                ctx.colors[ai],
                acfg,
                acfg.atom_gradient_strength,
                user_space=True,
                fog_color=ctx.fog_col if cfg.fog else None,
                fog_factor=ctx.fog_f[ai] if cfg.fog else 0.0,
            )
            grad_id = f"p{ai}"
            svg.append("  " + _sphere_gradient_def(grad_id, stops, sphere=(xi, yi, r_px)))
            fs_atom = blend_fog(stroke_atom, ctx.fog_col, ctx.fog_f[ai]) if cfg.fog else stroke_atom
        else:
            fog_amount = ctx.fog_f[ai] if cfg.fog else 0.0
            key = (
                ctx.color_hex[ai],
                acfg.hue_shift_factor,
                acfg.light_shift_factor,
                acfg.saturation_shift_factor,
                acfg.atom_gradient_strength,
                acfg.gradient,
                acfg.gradient_bands,
                fog_amount,
            )
            grad_id = ctx.atom_material_ids.get(key)
            if grad_id is None:
                grad_id = f"g{len(ctx.atom_material_ids)}"
                ctx.atom_material_ids[key] = grad_id
                stops = _sphere_gradient_stops(
                    ctx.colors[ai],
                    acfg,
                    acfg.atom_gradient_strength,
                    fog_color=ctx.fog_col if cfg.fog else None,
                    fog_factor=fog_amount,
                )
                ctx.atom_material_defs.append(
                    "    " + _sphere_gradient_def(grad_id, stops, banded=acfg.gradient == "bands")
                )
            fs_atom = blend_fog(stroke_atom, ctx.fog_col, fog_amount) if cfg.fog else stroke_atom
        svg.append(
            f'  {shape_geom} fill="url(#{grad_id})" stroke="{fs_atom}" stroke-width="{sw_ai:.1f}"{op_attr}{dof_attr}/>'
        )
    else:
        fill = ctx.colors[ai].blend(WHITE, acfg.atom_wash).hex if acfg.atom_wash > 0 else ctx.color_hex[ai]
        stroke = stroke_atom
        if cfg.fog:
            fill = blend_fog(fill, ctx.fog_col, ctx.fog_f[ai])
            stroke = blend_fog(stroke, ctx.fog_col, ctx.fog_f[ai])
        svg.append(f'  {shape_geom} fill="{fill}" stroke="{stroke}" stroke-width="{sw_ai:.1f}"{op_attr}{dof_attr}/>')

    if cfg.show_indices and not is_image:
        fmt = cfg.idx_format
        sym = ctx.symbols[ai]
        idx_text = f"{sym}{ai + 1}" if fmt == "sn" else (sym if fmt == "s" else str(ai + 1))
        svg.append(_text_svg(xi, yi, idx_text, ctx.fs_label, cfg.label_color, halo=False))

    if acfg.atoms_above_bonds and len(svg) > atom_layer_start:
        deferred_atom_layers.extend(svg[atom_layer_start:])
        del svg[atom_layer_start:]


def _paint_vdw_overlay(
    ctx: _PaintContext,
    svg: list[str],
    z_order: np.ndarray,
    vdw_set: set[int],
    vdw_radii: np.ndarray,
) -> None:
    """Emit the translucent VdW sphere overlay group on top of the molecule."""
    if not vdw_set:
        return
    cfg = ctx.cfg
    n = len(ctx.symbols)
    svg.append(f'  <g opacity="{cfg.vdw_opacity}">')

    interlock_polys: list[np.ndarray | None] | None = None
    if cfg.vdw_interlocking:
        active = np.array(sorted(vdw_set), dtype=np.intp)
        if active.size:
            polys_sub = compute_interlock_polygons(
                ctx.pos[active], vdw_radii[active], samples=cfg.vdw_interlock_samples
            )
            interlock_polys = [None] * n
            for k, ai in enumerate(active.tolist()):
                interlock_polys[ai] = polys_sub[k]

    vdw_sc = cfg.vdw_outline_color if cfg.vdw_outline_color is not None else cfg.atom_stroke_color
    vdw_grad_counter = itertools.count()
    vdw_material_ids: dict[str, str] = {}
    for ai in z_order:
        if ai not in vdw_set:
            continue
        vdw_sw = ctx.atoms[ai].vdw_stroke_width * ctx.scale_ratio
        stroke_attr = ""
        if vdw_sw > 0:
            stroke_col = ctx.color_hex[ai] if vdw_sc == "atom" else vdw_sc
            stroke_attr = f' stroke="{stroke_col}" stroke-width="{vdw_sw:.1f}" stroke-linejoin="round"'
        vr = vdw_radii[ai] * ctx.scale
        xi, yi = project_point(ctx.pos[ai], ctx.scale, ctx.cx, ctx.cy, ctx.canvas_w, ctx.canvas_h)
        poly = interlock_polys[ai] if interlock_polys is not None else None
        if poly is None:
            color = ctx.color_hex[ai]
            gid = vdw_material_ids.get(color)
            if gid is None:
                gid = f"vg{len(vdw_material_ids)}"
                vdw_material_ids[color] = gid
                stops = _sphere_gradient_stops(ctx.colors[ai], cfg, cfg.vdw_gradient_strength, vdw=True)
                definition = _sphere_gradient_def(gid, stops, banded=cfg.gradient == "bands")
                svg.append(f"    <defs>{definition}</defs>")
            svg.append(f'    <circle cx="{xi:.1f}" cy="{yi:.1f}" r="{vr:.1f}" fill="url(#{gid})"{stroke_attr}/>')
            continue

        xs = ctx.canvas_w / 2 + ctx.scale * (poly[:, 0] - ctx.cx)
        ys = ctx.canvas_h / 2 - ctx.scale * (poly[:, 1] - ctx.cy)
        if cfg.gradient == "bands":
            svg.append(
                "    "
                + _banded_polygon_svg(
                    np.column_stack((xs, ys)),
                    vr,
                    get_band_colors(ctx.colors[ai], cfg, cfg.vdw_gradient_strength),
                    stroke_attr=stroke_attr,
                )
            )
            continue

        stops = _sphere_gradient_stops(ctx.colors[ai], cfg, cfg.vdw_gradient_strength, vdw=True, user_space=True)
        gid = f"vgi{next(vdw_grad_counter)}"
        svg.append("    " + _sphere_gradient_def(gid, stops, sphere=(xi, yi, vr)))
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))
        svg.append(f'    <polygon points="{pts}" fill="url(#{gid})"{stroke_attr}/>')
    svg.append("  </g>")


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
    colors = [atom.color for atom in atoms]
    radii = np.array([atom.radius for atom in atoms])
    vdw_radii = np.array([atom.vdw_radius for atom in atoms])
    vdw_set = {i for i, atom in enumerate(atoms) if atom.vdw}

    ref_scale = (REFERENCE_CANVAS - 2 * cfg.padding) / REFERENCE_SPAN
    scale_ratio = scale / ref_scale
    bw = cfg.bond_width * scale_ratio
    fs_label = cfg.label_font_size * scale_ratio
    mesh_sw = max(2.0, 6.0 * scale_ratio)
    mesh_inner_sw = max(1.5, 3.5 * scale_ratio)

    if _log:
        logger.debug(
            "Render: %d atoms, %d bonds, scale=%.2f, center=(%.2f, %.2f)", n, graph.number_of_edges(), scale, cx, cy
        )

    z_order = np.argsort(pos[:, 2])
    z_rank = np.empty(n, dtype=int)
    z_rank[z_order] = np.arange(n)

    cbar_vmin: float | None = None
    cbar_vmax: float | None = None
    cbar_palette: str | None = None
    if cfg.cbar and scene.legend is not None:
        cbar_vmin, cbar_vmax, cbar_palette = scene.legend.vmin, scene.legend.vmax, scene.legend.palette
    elif cfg.cbar and cfg.esp_surface is not None:
        cbar_vmin = cfg.esp_surface.esp_vmin
        cbar_vmax = cfg.esp_surface.esp_vmax
        cbar_palette = cfg.cmap_palette or DEFAULT_ESP_PALETTE

    cb_extra_w = (
        colorbar_extra_width(cbar_vmin, cbar_vmax, fs_label, cfg.cbar_unit)
        if cbar_vmin is not None and cbar_vmax is not None
        else 0
    )
    cb_svg_w = canvas_w + cb_extra_w

    bonds, has_solid_bond = _drawing_bonds(scene)
    hidden = {i for i, atom in enumerate(atoms) if atom.hidden}
    zr = max(pos[:, 2].max() - pos[:, 2].min(), 1e-6)
    fog_d = np.clip((pos[:, 2].max() - pos[:, 2] - _FOG_NEAR) / zr, 0.0, 1.0)
    fog_f = fog_alpha(fog_d, cfg.fog_strength) if cfg.fog else np.zeros(n)
    fog_col = fog_target(cfg.background, cfg.fog_color)

    n_dof_levels = 20
    dof_buckets = [int(d * (n_dof_levels - 1) + 0.5) for d in fog_d] if cfg.dof else []
    glow_indices = {i for i, atom in enumerate(atoms) if atom.glow}

    ctx = _PaintContext(
        graph=graph,
        cfg=cfg,
        pos=pos,
        symbols=symbols,
        atoms=atoms,
        colors=colors,
        color_hex=[color.hex for color in colors],
        bond_endpoint_hex=[atom.endpoint_hex for atom in atoms],
        raw_vdw=np.array([atom.raw_vdw for atom in atoms]),
        radii=radii,
        px=canvas_w / 2 + scale * (pos[:, 0] - cx),
        py=canvas_h / 2 - scale * (pos[:, 1] - cy),
        is_image=[graph.nodes[nid].get("image", False) for nid in node_ids],
        has_solid_bond=has_solid_bond,
        aromatic_rings=[] if cfg.hide_bonds else graph.graph["aromatic_rings"],
        scale=scale,
        cx=cx,
        cy=cy,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        ref_scale=ref_scale,
        scale_ratio=scale_ratio,
        bw=bw,
        fs_label=fs_label,
        fog_f=fog_f,
        fog_col=fog_col,
        dof_buckets=dof_buckets,
        glow_indices=glow_indices,
        atom_material_ids={},
        atom_material_defs=[],
        bond_outline_layer=[],
        bond_capsules=[],
        collect_capsules=False,
        capsule_band=0,
        bs_counter=itertools.count(),
        shade_color_cache={},
    )

    # --- SVG header, background, and filter defs ---
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'viewBox="0 0 {cb_svg_w} {canvas_h}" width="{cb_svg_w}" height="{canvas_h}"'
        + (' style="background:transparent"' if cfg.transparent else "")
        + ">"
    ]
    if not cfg.transparent:
        svg.append(f'  <rect width="100%" height="100%" fill="{cfg.background}"/>')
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
            f'<feGaussianBlur stdDeviation="{cfg.glow_strength:.2f}"/></filter>'
        )
        svg.append("  </defs>")
    atom_defs_index = len(svg)

    # --- Back layers: convex hull, unit cell box, z-sorted surface overlays ---
    svg.extend(_convex_hull_svg(ctx, bonds))
    svg.extend(_cell_box_svg(ctx))
    overlays = _build_depth_overlays(ctx, svg, mesh_sw, mesh_inner_sw)
    overlay_idx = 0

    # --- Prepare z-interleaved vector arrows ---
    vec_origins = np.array([va.origin for va in cfg.vectors], dtype=float) if cfg.vectors else np.full((0, 3), np.nan)
    vec_lw = max(bw * 0.6, 1.5) if cfg.vectors else 0.0
    fs_vec = fs_label * 1.2 if cfg.vectors else 0.0
    pending_vecs = sorted(range(len(cfg.vectors)), key=lambda vi: vec_origins[vi][2]) if cfg.vectors else []
    pv_pos = 0
    vec_depth_tol = (
        32 * np.finfo(float).eps * max(np.abs(pos).max(initial=1.0), np.abs(vec_origins).max(initial=1.0))
        if cfg.vectors
        else 0.0
    )
    vec_tail3d: list[np.ndarray] = []
    vec_tip3d: list[np.ndarray] = []
    vec_head_front: list[bool] = []
    for vi, va in enumerate(cfg.vectors):
        tail3d, tip3d = vector_segment(va, cfg.vector_scale)
        vec_tail3d.append(tail3d)
        vec_tip3d.append(tip3d)
        host_ai = (
            va.host_atom if va.host_atom is not None else int(np.argmin(np.linalg.norm(pos - vec_origins[vi], axis=1)))
        )
        vec_head_front.append(bool(tip3d[2] > pos[host_ai][2] + radii[host_ai]))

    # --- Main depth-sorted molecule loop ---
    bond_schedule = _schedule_bonds(ctx, bonds, z_rank, hidden)
    ctx.collect_capsules = any(
        fill_phase == "both"
        and battrs.style == BondStyle.SOLID
        and not battrs.config.skeletal_style
        and bool(battrs.outline_color)
        and battrs.outline_width > 0
        and battrs.width > 0
        for outgoing in bond_schedule.values()
        for _, battrs, geom, fill_phase in outgoing
        if geom is not None
    )
    molecule_insert_idx = len(svg)
    band_slots: list[int] = []
    band_cap_start = 0

    def _close_capsule_band() -> None:
        nonlocal band_cap_start
        if ctx.collect_capsules and len(ctx.bond_capsules) > band_cap_start:
            band_slots.append(len(svg))
            ctx.capsule_band += 1
            band_cap_start = len(ctx.bond_capsules)

    deferred_atom_layers: list[str] = []
    atom_polys: list[np.ndarray | None] | None = None
    if cfg.atom_interlocking and n > 0:
        il_radii = radii.copy()
        if hidden:
            il_radii[list(hidden)] = 0.0
        atom_polys = compute_interlock_polygons(pos, il_radii, samples=cfg.vdw_interlock_samples)

    for ai in z_order:
        # Flush vectors behind this atom even if hidden (preserves depth markers).
        while pv_pos < len(pending_vecs) and vec_origins[pending_vecs[pv_pos]][2] <= pos[ai][2] + vec_depth_tol:
            vi = pending_vecs[pv_pos]
            va = cfg.vectors[vi]
            pv_pos += 1
            if va.draw_on_top:
                continue
            _close_capsule_band()
            fs = (va.font_size * scale_ratio) if va.font_size is not None else fs_vec
            lw = (va.width * scale_ratio) if va.width is not None else vec_lw
            _draw_arrow_svg(
                svg,
                vec_tail3d[vi],
                vec_tip3d[vi],
                va.color,
                va.label,
                lw,
                fs,
                scale,
                cx,
                cy,
                canvas_w,
                canvas_h,
                draw_head=not vec_head_front[vi],
            )

        if ai in hidden:
            continue

        while overlay_idx < len(overlays) and overlays[overlay_idx][0] < float(pos[ai][2]):
            _close_capsule_band()
            svg.extend(overlays[overlay_idx][1])
            overlay_idx += 1

        outgoing_bonds = bond_schedule.get(ai, ())
        # Phase 1 — bond outlines behind atom disc.
        for aj_int, battrs, geometry, fill_phase in outgoing_bonds:
            if fill_phase == "fill" and battrs.outline_color and battrs.outline_width > 0:
                _paint_bond(ctx, svg, ai, aj_int, battrs, geometry, phase="outline")

        _paint_atom(ctx, svg, ai, atom_polys, deferred_atom_layers)

        # Phase 2 — bond fills on top of atom disc.
        for aj_int, battrs, geometry, fill_phase in outgoing_bonds:
            if battrs.style != BondStyle.SOLID:
                _close_capsule_band()
            _paint_bond(ctx, svg, ai, aj_int, battrs, geometry, phase=fill_phase)

    if ctx.collect_capsules:
        band_slots.append(len(svg))
        _render_tube_visibility_outlines(ctx, svg, hidden, band_slots)
    if ctx.bond_outline_layer:
        svg[molecule_insert_idx:molecule_insert_idx] = ctx.bond_outline_layer
    while overlay_idx < len(overlays):
        svg.extend(overlays[overlay_idx][1])
        overlay_idx += 1

    # Flush vectors in front of all atoms, then deferred atoms, then front-protruding heads.
    while pv_pos < len(pending_vecs):
        vi = pending_vecs[pv_pos]
        va = cfg.vectors[vi]
        pv_pos += 1
        if va.draw_on_top:
            continue
        fs = (va.font_size * scale_ratio) if va.font_size is not None else fs_vec
        lw = (va.width * scale_ratio) if va.width is not None else vec_lw
        _draw_arrow_svg(
            svg,
            vec_tail3d[vi],
            vec_tip3d[vi],
            va.color,
            va.label,
            lw,
            fs,
            scale,
            cx,
            cy,
            canvas_w,
            canvas_h,
            draw_head=not vec_head_front[vi],
        )
    if deferred_atom_layers:
        svg.extend(deferred_atom_layers)
    for vi, va in enumerate(cfg.vectors):
        if va.draw_on_top or not vec_head_front[vi]:
            continue
        fs = (va.font_size * scale_ratio) if va.font_size is not None else fs_vec
        lw = (va.width * scale_ratio) if va.width is not None else vec_lw
        _draw_arrow_svg(
            svg,
            vec_tail3d[vi],
            vec_tip3d[vi],
            va.color,
            va.label,
            lw,
            fs,
            scale,
            cx,
            cy,
            canvas_w,
            canvas_h,
            draw_shaft=False,
        )

    # --- Top layers: density, ESP, VdW, annotations, on-top vectors, colorbar ---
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
                stroke_width=mesh_sw,
                mesh_inner_width=mesh_inner_sw,
            )
        )
    if cfg.esp_surface is not None:
        from xyzrender.esp import esp_surface_svg

        svg.extend(esp_surface_svg(cfg.esp_surface, scale, cx, cy, canvas_w, canvas_h, cfg.surface_opacity))
    _paint_vdw_overlay(ctx, svg, z_order, vdw_set, vdw_radii)
    if cfg.annotations:
        svg.extend(
            _annotations_svg(cfg, pos, hidden, scale, cx, cy, canvas_w, canvas_h, fog_f, fog_col, bw, fs_label, radii)
        )
    for vi, va in enumerate(cfg.vectors):
        if not va.draw_on_top:
            continue
        fs = (va.font_size * scale_ratio) if va.font_size is not None else fs_vec
        lw = (va.width * scale_ratio) if va.width is not None else vec_lw
        _draw_arrow_svg(
            svg, vec_tail3d[vi], vec_tip3d[vi], va.color, va.label, lw, fs, scale, cx, cy, canvas_w, canvas_h
        )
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

    if ctx.atom_material_defs:
        svg[atom_defs_index:atom_defs_index] = ["  <defs>", *ctx.atom_material_defs, "  </defs>"]
    svg.append("</svg>")
    raw = "\n".join(svg)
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
    # 'x' and suppress the label. Emit once (on the head pass) so split-phase
    # foreground vectors never double-draw.
    if px_len < arr:
        if not draw_head:
            return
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
            if ann.index in hidden:
                continue
            xi, yi = project_point(pos[ann.index], scale, cx, cy, canvas_w, canvas_h)
            if ann.on_atom:
                # NB: overlaps with --idx labels which also render at (xi, yi);
                # use on_atom=False (--stereo label) when combining with --idx.
                svg.append(_text_svg(xi, yi, ann.text, fs, col))
            else:
                svg.append(_text_svg(xi, yi + fs * cfg.label_offset, ann.text, fs, col))

        elif isinstance(ann, BondLabel):
            if ann.i in hidden or ann.j in hidden:
                continue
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
            if ann.i in hidden or ann.j in hidden or ann.k in hidden:
                continue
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
            if ann.i in hidden or ann.j in hidden or ann.k in hidden or ann.m in hidden:
                continue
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
            if all(atom in hidden for atom in ann.atoms):
                continue
            centroid = pos[list(ann.atoms)].mean(axis=0)
            cx2, cy2 = project_point(centroid, scale, cx, cy, canvas_w, canvas_h)
            svg.append(_text_svg(cx2, cy2, ann.text, fs, col))

    return svg
