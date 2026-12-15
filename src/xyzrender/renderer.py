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
from xyzrender.export import FONT_MONO, FONT_SANS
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
    elif contour is not None and any(lb.loops for lb in contour.lobes):
        if contour.lobe_x_min is not None:
            surface_bounds = (
                np.array([contour.lobe_x_min, contour.lobe_y_min]),
                np.array([contour.lobe_x_max, contour.lobe_y_max]),
            )
        else:
            surface_bounds = np.array([contour.x_min, contour.y_min]), np.array([contour.x_max, contour.y_max])
    if cfg.esp_surface is not None and cfg.esp_surface.outer_loops:
        esp = cfg.esp_surface
        if esp.img_bounds is not None:
            ex0, ex1, ey0, ey1 = esp.img_bounds
            surface_bounds = np.array([ex0, ey0]), np.array([ex1, ey1])
        else:
            surface_bounds = np.array([esp.x_min, esp.y_min]), np.array([esp.x_max, esp.y_max])
    if surface_bounds is not None:
        bounds.append(surface_bounds)
    for ms in cfg.mol_surfaces:
        if ms.lobe is not None and ms.lobe.loops:
            x0 = ms.lobe_x_min if ms.lobe_x_min is not None else ms.x_min
            y0 = ms.lobe_y_min if ms.lobe_y_min is not None else ms.y_min
            x1 = ms.lobe_x_max if ms.lobe_x_max is not None else ms.x_max
            y1 = ms.lobe_y_max if ms.lobe_y_max is not None else ms.y_max
            bounds.append((np.array([x0, y0]), np.array([x1, y1])))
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
    banded: bool | None = None,
    bands: int | None = None,
) -> str:
    """Serialize sphere shading stops with optional fog."""
    end = "1" if user_space else "100%"
    use_bands = (cfg.gradient == "bands") if banded is None else banded
    if use_bands:
        n_bands = cfg.gradient_bands if bands is None else bands
        palette = get_band_colors(color, cfg, strength, bands=n_bands)
        stops = [("0%", palette[0])]
        for index in range(n_bands - 1):
            offset = f"{(index + 1) / n_bands:.9g}"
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


@dataclass
class _PaintedBond:
    """Already-painted solid bond geometry stored per endpoint for adjacent-joint outline clipping."""

    x1: float
    y1: float
    x2: float
    y2: float
    r_cut: float
    clip_id: str = ""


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
    cb_svg_w: int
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
    painted_bonds: dict[int, list[_PaintedBond]]
    clip_tube_joints: bool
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
        from xyzrender.config import effective_surface_opacity
        from xyzrender.nci import nci_lobe_svg_items

        overlays.extend(
            nci_lobe_svg_items(
                cfg.nci_contours,
                effective_surface_opacity(cfg, default=cfg.nci_opacity),
                ctx.scale,
                ctx.cx,
                ctx.cy,
                ctx.canvas_w,
                ctx.canvas_h,
                surface_style=cfg.surface_style,
                stroke_width=mesh_sw,
                mesh_inner_width=mesh_inner_sw,
                outline_width=cfg.surface_outline_width * ctx.scale_ratio,
                outline_color=cfg.surface_outline_color,
                atom_pos=ctx.pos,
                atom_radii=ctx.radii,
                config=cfg,
            )
        )

    if cfg.pore_spheres and cfg.pore_node_ids:
        from xyzrender.contours import SCHEMATIC_STYLES, resolve_surface_bands
        from xyzrender.hull import pore_size_colors

        fp_colors = pore_size_colors(cfg.pore_node_ids, ctx.graph)
        raw_pore_colors = fp_colors if len(set(fp_colors)) > 1 else [cfg.pore_sphere_color] * len(cfg.pore_node_ids)
        pore_colors = [resolve_color(c) for c in raw_pore_colors]
        pore_flat = cfg.surface_style == "flat" or cfg.surface_gradient_strength <= 0
        pore_stepped = (cfg.gradient == "bands" or cfg.surface_bands is not None) and cfg.surface_style not in (
            "smooth",
            *SCHEMATIC_STYLES,
        )
        pore_grad_cache: dict[str, str] = {}
        if not pore_flat:
            svg.append("  <defs>")
            n_pb = (
                resolve_surface_bands("banded", cfg.surface_bands)
                if cfg.surface_bands is not None
                else cfg.gradient_bands
            )
            for hex_color in dict.fromkeys(pore_colors):
                gid = f"pore_{hex_color[1:]}"
                pore_grad_cache[hex_color] = gid
                stops = _sphere_gradient_stops(
                    Color.from_hex(hex_color),
                    cfg,
                    cfg.surface_gradient_strength,
                    banded=pore_stepped,
                    bands=n_pb,
                )
                svg.append("    " + _sphere_gradient_def(gid, stops, banded=pore_stepped))
            svg.append("  </defs>")
        pore_out_w = cfg.surface_outline_width * ctx.scale_ratio
        pore_stroke = (
            f'stroke="{cfg.surface_outline_color}" stroke-width="{pore_out_w:.2f}"'
            if pore_out_w > 0
            else 'stroke="none"'
        )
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
            fill_attr = pore_colors[pidx] if pore_flat else f"url(#{pore_grad_cache[pore_colors[pidx]]})"
            overlays.append(
                (
                    float(centroid[2]),
                    [
                        f'  <circle cx="{sx:.1f}" cy="{sy:.1f}" r="{sr:.1f}" '
                        f'fill="{fill_attr}" opacity="{cfg.pore_sphere_opacity:.2f}" {pore_stroke}/>'
                    ],
                )
            )

    if cfg.mo_contours is not None:
        from xyzrender.config import effective_surface_opacity

        mo_fog_z_front = float(ctx.pos[:, 2].max())
        mo_fog_z_range = float(max(ctx.pos[:, 2].max() - ctx.pos[:, 2].min(), 1e-6))
        overlays.extend(
            mo_lobe_svg_items(
                cfg.mo_contours,
                effective_surface_opacity(cfg),
                ctx.scale,
                ctx.cx,
                ctx.cy,
                ctx.canvas_w,
                ctx.canvas_h,
                surface_style=cfg.surface_style,
                stroke_width=mesh_sw,
                mesh_inner_width=mesh_inner_sw,
                outline_width=cfg.surface_outline_width * ctx.scale_ratio,
                outline_color=cfg.surface_outline_color,
                atom_pos=ctx.pos,
                atom_radii=ctx.radii,
                fog_enabled=cfg.fog,
                fog_strength=cfg.fog_strength,
                fog_col=ctx.fog_col,
                fog_z_front=mo_fog_z_front,
                fog_z_range=mo_fog_z_range,
                config=cfg,
            )
        )

    if cfg.dens_contours is not None and cfg.dens_contours.lobes:
        from xyzrender.config import effective_surface_opacity

        dens_lines = dens_layers_svg(
            cfg.dens_contours,
            effective_surface_opacity(cfg),
            ctx.scale,
            ctx.cx,
            ctx.cy,
            ctx.canvas_w,
            ctx.canvas_h,
            surface_style=cfg.surface_style,
            stroke_width=mesh_sw,
            mesh_inner_width=mesh_inner_sw,
            outline_width=cfg.surface_outline_width * ctx.scale_ratio,
            outline_color=cfg.surface_outline_color,
            config=cfg,
        )
        if dens_lines:
            overlays.append((cfg.dens_contours.lobes[0].z_depth, dens_lines))

    if cfg.esp_surface is not None and cfg.esp_surface.outer_loops:
        from xyzrender.config import effective_surface_opacity
        from xyzrender.esp import esp_surface_svg

        esp_lines = esp_surface_svg(
            cfg.esp_surface,
            ctx.scale,
            ctx.cx,
            ctx.cy,
            ctx.canvas_w,
            ctx.canvas_h,
            effective_surface_opacity(cfg),
            stroke_width=mesh_sw,
            mesh_inner_width=mesh_inner_sw,
            outline_width=cfg.surface_outline_width * ctx.scale_ratio,
            outline_color=cfg.surface_outline_color,
            clip_id="esp",
        )
        if esp_lines:
            overlays.append((cfg.esp_surface.z_depth, esp_lines))

    for i, ms in _iter_mol_surfaces(cfg, "interleaved"):
        ms_lines = _mol_surface_svg_lines(ctx, ms, mesh_sw, mesh_inner_sw, clip_id=f"msurf_{i}")
        if ms_lines:
            assert ms.lobe is not None
            overlays.append((ms.lobe.z_depth, ms_lines))

    # Stable sort preserves insertion order for ties, keeping NCI items coherent.
    overlays.sort(key=lambda x: x[0])
    return overlays


def _iter_mol_surfaces(cfg: RenderConfig, layer: str):
    """Yield ``(index, surface)`` for non-empty molecular surfaces on *layer*."""
    for i, ms in enumerate(cfg.mol_surfaces):
        if ms.layer == layer and ms.lobe is not None and ms.lobe.loops:
            yield i, ms


def _mol_surface_svg_lines(
    ctx: _PaintContext,
    ms,
    stroke_width: float = 1.5,
    mesh_inner_width: float = 0.8,
    *,
    clip_id: str | None = None,
) -> list[str]:
    """Emit SVG elements for one :class:`MolecularSurface`, preserving fallback outline colours."""
    from xyzrender.mol_surface import molecular_surface_svg

    cfg = ctx.cfg
    raw_w = ms.outline_width if ms.outline_width is not None else cfg.surface_outline_width
    out_w = raw_w * ctx.scale_ratio
    out_col = (ms.outline_color or cfg.surface_outline_color) if raw_w > 0 else None
    return molecular_surface_svg(
        ms,
        ctx.scale,
        ctx.cx,
        ctx.cy,
        ctx.canvas_w,
        ctx.canvas_h,
        stroke_width=stroke_width,
        mesh_inner_width=mesh_inner_width,
        outline_width=out_w,
        outline_color=out_col,
        config=cfg,
        clip_id=clip_id,
    )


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


# Tube bond outline strategy (zero-atom-scale styles: tube, mtube, wire, etc.):
#
# Tested alternatives and trade-offs:
# 1. Back-layer shadow (`bond_outline_layer` behind the molecule): buttery-smooth bonded joints
#    and minimal SVG, but foreground bonds lose crossing borders over rear bonds and outlines
#    cannot interleave with MO/NCI surfaces, pores, or vectors.
# 2. Global 2D capsule visibility clipping (sampled or analytical in NumPy): handles standalone
#    crossings, but duplicates the painter compositor, adds substantial code/CPU cost, and either
#    breaks depth interleaving against overlays/markers/dashes or lets later fills nibble caps.
# 3. SVG `<mask>` per joint (`<rect fill="white"/>` + black `<line>`s): clean and non-nested in
#    resvg/browsers/Inkscape, but ignored by cairosvg (breaking PDF export and PNG fallback) and
#    allocates an offscreen RGBA layer per mask.
# 4. Chosen: paint `[outline <line>, fill <line>]` at each bond's native painter slot and wrap
#    only the outline in nested SVG 1.0 `<g clip-path="url(#jc...)">` cutouts (outer rect minus
#    each already-painted adjacent solid bond's stadium, `clip-rule="evenodd"`). Nesting is
#    required because overlapping holes flip parity in a single evenodd/nonzero path; depth is
#    typically 1-3, each `<clipPath>` is cached once per bond, painter depth order is preserved
#    for all overlays/crossings, and clipping stays true vector in resvg, cairosvg/PDF, and browsers.
def _stadium_cutout_d(x1: float, y1: float, x2: float, y2: float, r: float, w: int, h: int) -> str:
    """Build an evenodd SVG cutout path: outer enclosing rectangle minus a rounded stadium."""
    ox0 = min(0.0, x1, x2) - r - 100.0
    oy0 = min(0.0, y1, y2) - r - 100.0
    ox1 = max(float(w), x1, x2) + r + 100.0
    oy1 = max(float(h), y1, y2) + r + 100.0
    outer = f"M {ox0:.1f},{oy0:.1f} H {ox1:.1f} V {oy1:.1f} H {ox0:.1f} Z"
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return (
            f"{outer} M {x1 - r:.2f},{y1:.2f} "
            f"A {r:.2f},{r:.2f} 0 1,0 {x1 + r:.2f},{y1:.2f} "
            f"A {r:.2f},{r:.2f} 0 1,0 {x1 - r:.2f},{y1:.2f} Z"
        )
    nx, ny = -dy / length * r, dx / length * r
    return (
        f"{outer} M {x1 + nx:.2f},{y1 + ny:.2f} L {x2 + nx:.2f},{y2 + ny:.2f} "
        f"A {r:.2f},{r:.2f} 0 0,0 {x2 - nx:.2f},{y2 - ny:.2f} "
        f"L {x1 - nx:.2f},{y1 - ny:.2f} "
        f"A {r:.2f},{r:.2f} 0 0,0 {x1 + nx:.2f},{y1 + ny:.2f} Z"
    )


def _joint_clip_ids(ctx: _PaintContext, svg: list[str], ai: int, aj: int) -> list[str]:
    """Return lazily emitted ``<clipPath>`` IDs for already-painted adjacent solid bonds."""
    clip_ids: list[str] = []
    seen: set[int] = set()
    for atom in (ai, aj):
        for pb in ctx.painted_bonds.get(atom, ()):
            pid = id(pb)
            if pid in seen:
                continue
            seen.add(pid)
            if not pb.clip_id:
                pb.clip_id = f"jc{next(ctx.bs_counter)}"
                d = _stadium_cutout_d(pb.x1, pb.y1, pb.x2, pb.y2, pb.r_cut, ctx.cb_svg_w, ctx.canvas_h)
                svg.append(f'  <defs><clipPath id="{pb.clip_id}"><path d="{d}" clip-rule="evenodd"/></clipPath></defs>')
            clip_ids.append(pb.clip_id)
    return clip_ids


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
    clip_tube = ctx.clip_tube_joints and w > 0 and has_outline
    group_translucent = clip_tube and phase == "both" and bool(op_attr)
    inner_op = "" if group_translucent else op_attr
    if group_translucent:
        svg.append(f"  <g{op_attr}>")

    if phase != "fill" and has_outline:
        stroke = _bond_outline_stroke(ctx, svg, lx1, ly1, lx2, ly2, stroke_i, stroke_j)
        ow = w + 2 * stroke_w
        line = (
            f'  <line x1="{lx1:.1f}" y1="{ly1:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
            f'stroke="{stroke}" stroke-width="{ow:.1f}" stroke-linecap="round"{dash}{inner_op}/>'
        )
        if clip_tube:
            cids = _joint_clip_ids(ctx, svg, ai, aj)
            for cid in cids:
                line = f'<g clip-path="url(#{cid})">{line.strip()}</g>'
            svg.append(f"  {line.strip()}")
        elif phase == "both":
            ctx.bond_outline_layer.append(line)
        else:
            svg.append(line)
    if phase == "outline":
        return

    if not by_element:
        stroke = _shaded_stroke(ctx, svg, color_hex, lx1, ly1, lx2, ly2, w, lpx, lpy, shade)
        svg.append(
            f'  <line x1="{lx1:.1f}" y1="{ly1:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
            f'stroke="{stroke}" stroke-width="{w:.1f}" stroke-linecap="round"{dash}{inner_op}/>'
        )
    else:
        avg_fog = (fi + fj) / 2
        c1 = blend_fog(ci_hex, ctx.fog_col, avg_fog) if ctx.cfg.fog else ci_hex
        c2 = blend_fog(cj_hex, ctx.fog_col, avg_fog) if ctx.cfg.fog else cj_hex
        if c1 == c2:
            stroke = _shaded_stroke(ctx, svg, c1, lx1, ly1, lx2, ly2, w, lpx, lpy, shade)
            svg.append(
                f'  <line x1="{lx1:.1f}" y1="{ly1:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
                f'stroke="{stroke}" stroke-width="{w:.1f}" stroke-linecap="round"{dash}{inner_op}/>'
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
                    f'stroke="url(#{sid})" stroke-width="{w:.1f}" stroke-linecap="round"{dash}{inner_op}/>'
                )
            else:
                xm = lx1 + (lx2 - lx1) * t
                ym = ly1 + (ly2 - ly1) * t
                s1 = _shaded_stroke(ctx, svg, c1, lx1, ly1, xm, ym, w, lpx, lpy, shade)
                svg.append(
                    f'  <line x1="{lx1:.1f}" y1="{ly1:.1f}" x2="{xm:.1f}" y2="{ym:.1f}" '
                    f'stroke="{s1}" stroke-width="{w:.1f}" stroke-linecap="round"{dash}{inner_op}/>'
                )
                s2 = _shaded_stroke(ctx, svg, c2, xm, ym, lx2, ly2, w, lpx, lpy, shade)
                svg.append(
                    f'  <line x1="{xm:.1f}" y1="{ym:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" '
                    f'stroke="{s2}" stroke-width="{w:.1f}" stroke-linecap="round"{dash}{inner_op}/>'
                )

    if group_translucent:
        svg.append("  </g>")

    if ctx.clip_tube_joints and not dash and w > 0 and not op_attr:
        pb = _PaintedBond(lx1, ly1, lx2, ly2, max(0.25, 0.5 * w - 0.15))
        ctx.painted_bonds.setdefault(ai, []).append(pb)
        ctx.painted_bonds.setdefault(aj, []).append(pb)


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
    eff_r = ctx.radii.copy()
    for m in range(len(eff_r)):
        if m not in ctx.has_solid_bond:
            eff_r[m] = _atom_glyph(
                ctx.graph.nodes[m],
                ctx.cfg,
                ctx.ref_scale,
                has_solid_bond=False,
                interlocked=ctx.cfg.atom_interlocking and bool(ctx.radii[m] > 0.0),
            )[0]
    start = ctx.pos[bi] + unit * (eff_r[bi] * 0.9)[:, None]
    end = ctx.pos[bj] - unit * (eff_r[bj] * 0.9)[:, None]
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
        half_bw = 0.5 * attrs.width * ctx.scale_ratio
        fill_phase = (
            "fill"
            if (
                not attrs.config.skeletal_style
                and ctx.radii[first] * ctx.scale >= half_bw
                and ctx.radii[second] * ctx.scale >= half_bw
            )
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
            fog_amount = float(ctx.fog_f[ai]) if cfg.fog else 0.0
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
        cbar_palette = cfg.esp_surface.palette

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
    fog_f = np.round(fog_alpha(fog_d, cfg.fog_strength), 2) if cfg.fog else np.zeros(n)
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
        cb_svg_w=cb_svg_w,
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
        painted_bonds={},
        clip_tube_joints=False,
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

    # --- Back layers: back molecular surfaces, convex hull, unit cell box, z-sorted surface overlays ---
    for i, ms in _iter_mol_surfaces(cfg, "back"):
        svg.extend(_mol_surface_svg_lines(ctx, ms, mesh_sw, mesh_inner_sw, clip_id=f"msurf_{i}"))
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
    ctx.clip_tube_joints = any(
        fill_phase == "both"
        and not battrs.config.skeletal_style
        and bool(battrs.outline_color)
        and battrs.outline_width > 0
        and battrs.width > 0
        for outgoing in bond_schedule.values()
        for _, battrs, geom, fill_phase in outgoing
        if geom is not None
    )
    molecule_insert_idx = len(svg)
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
            svg.extend(overlays[overlay_idx][1])
            overlay_idx += 1

        outgoing_bonds = bond_schedule.get(ai, ())
        disc_r_px = (
            radii[ai]
            if radii[ai] > 0.0
            else (
                _atom_glyph(
                    ctx.graph.nodes[ai],
                    cfg,
                    ref_scale,
                    has_solid_bond=False,
                    interlocked=atom_polys is not None and atom_polys[ai] is not None,
                )[0]
                if ai not in ctx.has_solid_bond
                else 0.0
            )
        ) * scale
        # Phase 1 — bond outlines behind atom disc (when disc covers bond width; skeletal stays single-pass).
        for aj_int, battrs, geometry, fill_phase in outgoing_bonds:
            split_outline = fill_phase == "fill" or (
                ctx.clip_tube_joints
                and disc_r_px >= 0.5 * battrs.width * scale_ratio
                and not battrs.config.skeletal_style
            )
            if split_outline and battrs.outline_color and battrs.outline_width > 0:
                _paint_bond(ctx, svg, ai, aj_int, battrs, geometry, phase="outline")

        _paint_atom(ctx, svg, ai, atom_polys, deferred_atom_layers)

        # Phase 2 — bond fills on top of atom disc (plus clipped outlines for tube joints).
        for aj_int, battrs, geometry, fill_phase in outgoing_bonds:
            p2 = (
                "fill"
                if (
                    fill_phase == "both"
                    and ctx.clip_tube_joints
                    and disc_r_px >= 0.5 * battrs.width * scale_ratio
                    and not battrs.config.skeletal_style
                    and battrs.outline_color
                    and battrs.outline_width > 0
                )
                else fill_phase
            )
            _paint_bond(ctx, svg, ai, aj_int, battrs, geometry, phase=p2)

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

    # --- Top layers: molecular surfaces, VdW, annotations, on-top vectors, colorbar ---
    for i, ms in _iter_mol_surfaces(cfg, "front"):
        svg.extend(_mol_surface_svg_lines(ctx, ms, mesh_sw, mesh_inner_sw, clip_id=f"msurf_{i}"))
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
                f'font-family="{FONT_SANS}" text-anchor="middle" font-weight="bold">{escaped_label}</text>'
            )


def _text_svg(x: float, y: float, text: str, font_size: float, color: str, *, halo: bool = True) -> str:
    """SVG <text> element, bold, with optional white halo for legibility over bond lines.

    Halo is rendered as a separate stroke-only element underneath rather than via
    ``paint-order:stroke`` which is unsupported by CairoSVG (breaks PNG/PDF export).
    """
    escaped = html.escape(text, quote=False)
    attrs = (
        f'x="{x:.1f}" y="{y:.1f}" font-family="{FONT_MONO}" font-size="{font_size:.1f}px" '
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
