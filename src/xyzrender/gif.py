"""GIF animation generation for xyzrender."""

from __future__ import annotations

import copy
import logging
import pickle
import sys
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from html import escape
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from xyzrender.align import (
    apply_companion_pose,
    canonical_frame_scene,
    resolve_frame_rotation,
)
from xyzrender.annotations import bind_annotations, remap_annotations, remap_vector_hosts
from xyzrender.appearance import bind_appearance, capture_hydrogen_visibility
from xyzrender.cmap import validate_cmap_selection
from xyzrender.export import svg_to_png_bytes
from xyzrender.renderer import (
    DrawingScene,
    _paint_svg,
    animation_viewport,
    apply_frame_pose,
    drawing_scene,
    scene_bounds,
)
from xyzrender.surfaces import BoundSurface, prime_surface_rotation_bounds, recompute_surface
from xyzrender.types import BOND_APPEARANCE, Molecule, PreparedScene, SceneState, SurfaceCache, SurfParams, VoidParams
from xyzrender.utils import RigidTransform
from xyzrender.utils import axis_angle_matrix as _axis_angle_matrix

logger = logging.getLogger(__name__)

# A small non-zero margin avoids rendering two bonded atom centres at exactly
# the same point. The limiter otherwise follows the true bond-distance internal
# coordinate, so bending/rotation is not mistaken for bond compression.
_MIN_BONDED_DISTANCE_ANGSTROM = 0.05
_TARGET_ACTIVE_RMS_DISPLACEMENT_ANGSTROM = 0.25
_ACTIVE_DISPLACEMENT_FRACTION = 0.10
_MMAP_THRESHOLD_BYTES = 1024 * 1024

_SURFACE_ARRAY_FIELDS: dict[str, tuple[str, ...]] = {
    "BoundSurface": ("cube", "aux_cube"),
    "SurfaceCache": (
        "prepared_cubes",
        "refined_cubes",
        "binary_cubes",
        "active_cells",
        "mo_lobe_batches",
        "nci_worker_data",
        "cavity_vol",
    ),
    "CubeData": ("grid_data",),
    "MOLobeBatch": ("abs_g", "halos", "lobe_id_flat", "cell_owner_flat", "surf_centers_ang"),
    "_ActiveIsosurfaceCells": ("active_flat", "surf_centers"),
    "CavityVolume3D": ("voxels_3d", "cube"),
}


@dataclass(frozen=True, slots=True)
class _MmapArrayRef:
    path: str


def _map_shared_surfaces(
    surfaces: tuple[BoundSurface, ...],
    caches: tuple[SurfaceCache, ...],
    fn: Callable[[Any], Any],
) -> tuple[tuple[BoundSurface, ...], tuple[SurfaceCache, ...]]:
    memo: dict[int, Any] = {}

    def _walk(obj: Any) -> Any:
        if isinstance(obj, (np.ndarray, _MmapArrayRef)):
            return fn(obj)
        if obj is None or isinstance(obj, (int, float, str, bool, bytes)):
            return obj
        key = id(obj)
        if key in memo:
            return memo[key]
        if isinstance(obj, tuple):
            out: Any = tuple(_walk(v) for v in obj)
        elif isinstance(obj, dict):
            out = {k: _walk(v) for k, v in obj.items()}
        elif (attr_names := _SURFACE_ARRAY_FIELDS.get(type(obj).__name__)) is not None:
            out = replace(obj, **{name: _walk(getattr(obj, name)) for name in attr_names})
        else:
            return obj
        memo[key] = out
        return out

    return _walk(surfaces), _walk(caches)


def _spill_shared_surfaces(
    surfaces: tuple[BoundSurface, ...],
    caches: tuple[SurfaceCache, ...],
    spool_dir: Path,
    *,
    threshold: int | None = None,
) -> tuple[tuple[BoundSurface, ...], tuple[SurfaceCache, ...]]:
    eff_threshold = _MMAP_THRESHOLD_BYTES if threshold is None else threshold
    seen: dict[int, _MmapArrayRef] = {}

    def _spill(val: Any) -> Any:
        if not isinstance(val, np.ndarray) or val.nbytes < eff_threshold:
            return val
        if (ref := seen.get(id(val))) is not None:
            return ref
        out_path = spool_dir / f"shared_{len(seen)}.npy"
        np.save(out_path, val if val.flags.c_contiguous else np.ascontiguousarray(val), allow_pickle=False)
        ref = _MmapArrayRef(str(out_path))
        seen[id(val)] = ref
        return ref

    return _map_shared_surfaces(surfaces, caches, _spill)


def _restore_shared_surfaces(
    surfaces: tuple[BoundSurface, ...],
    caches: tuple[SurfaceCache, ...],
) -> tuple[tuple[BoundSurface, ...], tuple[SurfaceCache, ...]]:
    loaded: dict[str, np.ndarray] = {}

    def _restore(val: Any) -> Any:
        if not isinstance(val, _MmapArrayRef):
            return val
        if val.path not in loaded:
            loaded[val.path] = np.load(val.path, mmap_mode="r")
        return loaded[val.path]

    return _map_shared_surfaces(surfaces, caches, _restore)


def _progress(current: int, total: int) -> None:
    """Overwrite the current line with a progress indicator."""
    if not logger.isEnabledFor(logging.INFO):
        return
    sys.stderr.write(f"\r  frame {current}/{total}")
    if current == total:
        sys.stderr.write("\n")
    sys.stderr.flush()


ROTATION_AXES = [
    "x",
    "y",
    "z",
    "-x",
    "-y",
    "-z",
    "xy",
    "xz",
    "yz",
    "yx",
    "zx",
    "zy",
    "-xy",
    "-xz",
    "-yz",
    "-yx",
    "-zx",
    "-zy",
]


def _rotation_axis(axis_str: str, *, lattice: np.ndarray | None) -> tuple[np.ndarray, float]:
    """Convert axis string to (unit_axis_vector, sign).

    Returns a unit vector defining the rotation axis and a sign (+1/-1)
    for direction. Uses true axis-angle rotation (Rodrigues), not Euler angles.

    Single axes: ``x`` → (1,0,0), ``y`` → (0,1,0), ``z`` → (0,0,1).
    Diagonal axes: ``xy`` → (1,1,0)/sqrt(2), a 45-degree axis between x and y.
    Reversed diagonals: ``yx`` → (1,-1,0)/sqrt(2), the other 45-degree diagonal.
    The ``-`` prefix reverses the rotation direction.

    Crystallographic hkl: a 3-digit string such as ``111``, ``110``, ``001``
    converts Miller indices to a Cartesian axis using the lattice vectors
    supplied by the caller. Cartesian-only dynamic motion passes None.
    Only single-digit Miller indices (0-9) per component are supported.
    """
    sign = -1.0 if axis_str.startswith("-") else 1.0
    ax = axis_str.lstrip("-")

    # Crystallographic hkl format: all-digit string of length 3
    if ax.isdigit() and len(ax) == 3:
        if lattice is None:
            msg = f"Crystallographic axis {axis_str!r} requires crystal lattice data (--cell or crystal input)"
            raise ValueError(msg)
        h, k, l_idx = int(ax[0]), int(ax[1]), int(ax[2])
        v = h * lattice[0] + k * lattice[1] + l_idx * lattice[2]
        norm = float(np.linalg.norm(v))
        if norm < 1e-10:
            msg = f"Crystallographic axis [{ax}] has zero length (h={h}, k={k}, l={l_idx})"
            raise ValueError(msg)
        return v / norm, sign

    _unit = {"x": np.array([1.0, 0.0, 0.0]), "y": np.array([0.0, 1.0, 0.0]), "z": np.array([0.0, 0.0, 1.0])}

    if len(ax) == 1:
        return _unit[ax], sign

    # Two-axis diagonal: order determines which diagonal
    # xy → (1,1,0), yx → (1,-1,0) — two perpendicular 45° diagonals
    _idx = {"x": 0, "y": 1, "z": 2}
    first, second = _idx[ax[0]], _idx[ax[1]]
    v = np.zeros(3)
    v[first] = 1.0
    v[second] = 1.0 if first < second else -1.0
    return v / np.linalg.norm(v), sign


def _rotation_angles(
    n_frames: int,
    *,
    sign: float = 1.0,
    degrees: float = 360.0,
    bounce_degrees: float | None = None,
) -> np.ndarray:
    """Compute per-frame rotation angles (sinusoidal bounce or linear sweep)."""
    if bounce_degrees is not None:
        phase = (np.arange(n_frames, dtype=float) / float(n_frames)) * 2.0 * np.pi
        return sign * bounce_degrees * np.sin(phase)
    return sign * (degrees / n_frames) * np.arange(n_frames, dtype=float)


def _transform_frames(
    frames: list[dict], rotation: np.ndarray, *, recenter: bool, center: np.ndarray | None = None
) -> list[dict]:
    """Apply one view policy while retaining source identity and known motion."""
    transformed = []
    for frame in frames:
        pos = np.asarray(frame["positions"], dtype=float)
        frame_center = pos.mean(axis=0) if center is None else center
        pose = RigidTransform(rotation, frame_center, np.zeros(3) if recenter else frame_center)
        previous = frame.get("_pose")
        transformed.append(
            {**frame, "positions": pose.points(pos).tolist(), "_pose": previous.then(pose) if previous else pose}
        )
    return transformed


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import networkx as nx
    from xyzgraph.nci import NCIAnalyzer

    from xyzrender.types import CellData, RenderConfig, VibrationFrames


def _copy_ts_nci_attrs(target: "nx.Graph", reference: "nx.Graph") -> None:
    """Copy TS/NCI/bond_type edge attributes from reference onto target where edges exist."""
    for u, v, d in reference.edges(data=True):
        if target.has_edge(u, v):
            for attr in ("TS", "NCI", "bond_type"):
                if attr in d:
                    target[u][v][attr] = d[attr]


def _validate_manual_ts_bonds(ts_graph: "nx.Graph", ts_bonds: list[tuple[int, int]]) -> None:
    """Validate renderer-only TS pairs against the vibration graph."""
    n_atoms = ts_graph.number_of_nodes()
    for i, j in ts_bonds:
        if i == j:
            msg = f"--ts-bond cannot connect atom {i + 1} to itself"
            raise ValueError(msg)
        if not (0 <= i < n_atoms and 0 <= j < n_atoms):
            msg = f"--ts-bond pair ({i + 1}, {j + 1}) out of range for molecule with {n_atoms} atoms"
            raise ValueError(msg)


def _scale_vibration_frames(frames: list[dict], scale: float) -> list[dict]:
    """Scale vibrational displacements about the equilibrium (first) frame."""
    if scale == 1.0:
        return frames
    equilibrium = np.asarray(frames[0]["positions"], dtype=float)
    scaled = []
    for frame in frames:
        new_frame = dict(frame)
        positions = np.asarray(frame["positions"], dtype=float)
        new_frame["positions"] = (equilibrium + scale * (positions - equilibrium)).tolist()
        scaled.append(new_frame)
    return scaled


def _normal_mode_normalization_scale(frames: list[dict]) -> float:
    """Return a scalar giving active atoms a consistent 0.25 Å RMS amplitude."""
    equilibrium = np.asarray(frames[0]["positions"], dtype=float)
    displacements = np.asarray([np.asarray(frame["positions"], dtype=float) - equilibrium for frame in frames])
    peak_by_atom = np.linalg.norm(displacements, axis=2).max(axis=0)
    peak = float(peak_by_atom.max(initial=0.0))
    if peak < 1e-12:
        return 1.0
    active = peak_by_atom >= _ACTIVE_DISPLACEMENT_FRACTION * peak
    active_rms = float(np.sqrt(np.mean(np.square(peak_by_atom[active]))))
    return _TARGET_ACTIVE_RMS_DISPLACEMENT_ANGSTROM / active_rms


def _limit_normal_mode_scale(frames: list[dict], graph: "nx.Graph", requested_scale: float) -> float:
    """Cap amplitude before a bonded-distance internal coordinate reaches zero."""
    equilibrium = np.asarray(frames[0]["positions"], dtype=float)
    safe_scale = requested_scale
    n_atoms = len(equilibrium)
    for i, j in graph.edges():
        if not isinstance(i, int) or not isinstance(j, int) or not (0 <= i < n_atoms and 0 <= j < n_atoms):
            continue
        bond = equilibrium[j] - equilibrium[i]
        bond_length = float(np.linalg.norm(bond))
        if bond_length < 1e-12:
            continue
        for frame in frames:
            positions = np.asarray(frame["positions"], dtype=float)
            relative_displacement = (positions[j] - equilibrium[j]) - (positions[i] - equilibrium[i])
            # Solve |bond + scale * relative_displacement|² = min_distance².
            # The smaller positive root is the first unsafe amplitude. If the
            # discriminant is negative, the atoms miss one another and the
            # motion is a bend/rotation rather than a collision.
            a = float(relative_displacement @ relative_displacement)
            b = 2.0 * float(bond @ relative_displacement)
            c = bond_length**2 - _MIN_BONDED_DISTANCE_ANGSTROM**2
            if a < 1e-15 or b >= 0:
                continue
            discriminant = b * b - 4.0 * a * c
            if discriminant >= 0:
                first_unsafe_scale = (-b - np.sqrt(discriminant)) / (2.0 * a)
                if first_unsafe_scale > 0:
                    safe_scale = min(safe_scale, first_unsafe_scale)
    return safe_scale


def _format_vibrational_frequency(frequency: float) -> str:
    """Format a signed vibrational wavenumber for a GIF frame label."""
    return f"\u03bd\u0303 = {frequency:.1f} cm⁻¹"


def _frequency_label_layout(config: "RenderConfig") -> tuple[int, int, float]:
    """Return font size, halo width and top offset in output pixels."""
    # Match the renderer's convention: style sizes refer to an 800 px canvas.
    canvas_scale = config.canvas_size / 800
    font_size = max(1, round(max(20.0, config.label_font_size * 1.25) * canvas_scale))
    return font_size, max(1, round(font_size / 15)), max(4.0, 12.0 * canvas_scale)


@lru_cache(maxsize=8)
def _render_label_header(
    width: int,
    label: str,
    font_size: int,
    stroke_width: int,
    label_top: float,
    header_height: int,
    stroke_color: str,
    label_color: str,
) -> bytes:
    """Rasterize the static frequency header overlay once per unique layout."""
    from xyzrender.export import FONT_SANS, svg_to_png_exact

    text_attrs = (
        f'x="50%" y="{label_top:.1f}" '
        f'font-family="{FONT_SANS}" '
        f'font-size="{font_size}px" text-anchor="middle" dominant-baseline="hanging"'
    )
    label_text = escape(label)
    label_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{header_height}">'
        f'<text {text_attrs} fill="none" stroke="{stroke_color}" '
        f'stroke-width="{stroke_width}" stroke-linejoin="round">{label_text}</text>'
        f'<text {text_attrs} fill="{label_color}">{label_text}</text></svg>'
    )
    return svg_to_png_exact(label_svg, width, header_height)


def _add_png_label(png_data: bytes, label: str, config: "RenderConfig") -> bytes:
    """Add a separate label header, preserving the complete rendered frame."""
    from PIL import Image

    image = Image.open(BytesIO(png_data)).convert("RGBA")
    font_size, stroke_width, label_top = _frequency_label_layout(config)
    header_height = int(np.ceil(label_top + font_size + stroke_width + 4))
    bg_transparent = (
        config.transparent or not config.background or config.background.strip().lower() in ("none", "transparent")
    )
    stroke_color = "none" if bg_transparent else config.background
    overlay_data = _render_label_header(
        image.width,
        label,
        font_size,
        stroke_width,
        label_top,
        header_height,
        stroke_color,
        config.label_color,
    )
    overlay = Image.open(BytesIO(overlay_data)).convert("RGBA")
    canvas_bg: str | tuple[int, int, int, int] = (0, 0, 0, 0) if bg_transparent else config.background
    labelled = Image.new("RGBA", (image.width, image.height + header_height), canvas_bg)
    labelled.alpha_composite(overlay)
    labelled.paste(image, (0, header_height))
    output = BytesIO()
    labelled.save(output, format="PNG")
    return output.getvalue()


def _render_vibration_gif(
    mol: Molecule,
    config: RenderConfig,
    output: str,
    *,
    state: SceneState | None = None,
    gif_vib: int | None = None,
    vib_scale: float = 1.0,
    vib_label: bool = False,
    fps: int = 10,
    axis: str | None = None,
    n_frames: int | None = None,
    bounce_degrees: float | None = None,
    reference_graph: nx.Graph | None = None,
    detect_nci: bool | str | list[str] = False,
    labels: Sequence[str | Sequence[str]] | None = None,
    label_file: str | None = None,
    stereo: bool | list[str] = False,
    stereo_style: str = "atom",
) -> None:
    """Consume admitted generated sources; source and view policy are separate.

    The caller supplies an owned actual reference. Its chemistry is retained;
    the immutable generated sources own animation coordinates and cells.
    """
    vibration = cast("VibrationFrames", mol._vibration)
    is_normal_mode = gif_vib is not None
    mode = vibration.mode
    reference_source = vibration.sources[vibration.reference_idx]
    frames = [source.to_frame() for source in vibration.sources]
    frequencies = vibration.frequencies
    reference_pose = mol._source().pose
    retain_view = mol.oriented and not config.auto_orient
    config, base_state = canonical_frame_scene(config, state if state is not None else SceneState(), reference_pose)
    mol._apply_pose(reference_pose.inverse())
    ts_graph = mol.graph

    # Contacts are typed reference data; displayed edges/centroids are rebuilt
    # from frame coordinates, independently of fixed chemical topology.
    admitted_ncis = ts_graph.graph.get("ncis")
    from xyzrender.readers import _clear_nci_decoration

    _clear_nci_decoration(ts_graph)

    bind_annotations(config, ts_graph, labels=labels, label_file=label_file, stereo=stereo, stereo_style=stereo_style)
    capture_hydrogen_visibility(ts_graph, config)
    fixed_frame_center = np.asarray(frames[0]["positions"], dtype=float).mean(axis=0) if is_normal_mode else None

    normalization_scale = _normal_mode_normalization_scale(frames) if is_normal_mode else 1.0
    requested_cartesian_scale = normalization_scale * vib_scale
    effective_scale = (
        _limit_normal_mode_scale(frames, ts_graph, requested_cartesian_scale)
        if is_normal_mode
        else requested_cartesian_scale
    )
    if is_normal_mode and effective_scale < requested_cartesian_scale:
        logger.warning(
            "Reduced effective vib_scale from %.3g to %.3g to prevent a bonded distance reaching zero",
            vib_scale,
            effective_scale / normalization_scale,
        )
    frames = _scale_vibration_frames(frames, effective_scale)
    selected_frequency = None if frequencies is None else float(frequencies[mode])
    if selected_frequency is not None and selected_frequency < 0 and is_normal_mode:
        msg = (
            f"render_gif(gif_vib={mode}) cannot display imaginary frequency "
            f"{selected_frequency:.1f} cm⁻¹; use gif_ts=True explicitly for a transition-state animation"
        )
        raise ValueError(msg)
    frame_label = None
    if vib_label:
        if selected_frequency is None:
            msg = "Vibrational frequency labels require a QM output file with calculated frequencies"
            raise ValueError(msg)
        frame_label = _format_vibrational_frequency(selected_frequency)

    _validate_manual_ts_bonds(ts_graph, config.ts_bonds)

    from xyzrender.nci_filter import _filter_nci_types, resolve_nci_types

    if not detect_nci and (reference_source.nci_types is None or reference_source.nci_types):
        selected_nci_types = reference_source.nci_types
    else:
        selected_nci_types = resolve_nci_types(detect_nci)
    fixed_ncis = None
    if admitted_ncis is not None and selected_nci_types == reference_source.nci_types:
        fixed_ncis = admitted_ncis
    elif selected_nci_types is None or selected_nci_types:
        from xyzgraph import detect_ncis

        fixed_ncis = _filter_nci_types(detect_ncis(ts_graph), selected_nci_types)

    # Reference atoms stay unscaled; normal/TS centering remains explicit.
    orientation = resolve_frame_rotation(
        [(data["symbol"], tuple(data["position"])) for _, data in ts_graph.nodes(data=True) if data["symbol"] != "*"],
        np.array(frames[0]["positions"]),
        reference_graph=reference_graph,
        known_rotation=reference_pose.rotation if mol.oriented else None,
        auto_orient=config.auto_orient,
    )
    if orientation is not None:
        frames = _transform_frames(
            frames,
            orientation,
            recenter=is_normal_mode or (reference_graph is None and not retain_view),
            center=fixed_frame_center,
        )
    config.auto_orient = False

    rotation_center = np.asarray(frames[0]["positions"], dtype=float).mean(axis=0) if is_normal_mode else None

    if axis is None:
        if n_frames is not None:
            logger.warning("n_frames is ignored without axis")
        # Fixed viewport across all frames so every PNG has identical dimensions
        center = _frame_center(frames, config, base_state, reference_frame=frames[0] if is_normal_mode else None)

        # graphRC's frames are already a full oscillation cycle — just loop
        logger.info("Rendering vibration GIF (%d frames)", len(frames))
        pngs = _render_frames(
            ts_graph,
            frames,
            config,
            base_state,
            center=center,
            fixed_ncis=fixed_ncis,
            frame_label=frame_label,
        )
        _stitch_gif(pngs, output, fps)
        logger.info("Wrote %s", output)
        return

    n_vib = len(frames)
    rotations = max(1, round(n_frames / n_vib)) if n_frames is not None else 3
    total = n_vib * rotations
    if n_frames is not None and total != n_frames:
        logger.info("Rounded --rot-frames %d -> %d (%d vib x %d rotations)", n_frames, total, n_vib, rotations)

    # Cycle vibration frames for the full rotation
    all_frames = [frames[i % n_vib] for i in range(total)]

    axis_vec, axis_sign = _rotation_axis(axis, lattice=None)

    # Fixed viewport across all frames so every PNG has identical dimensions
    center = _frame_center(
        frames,
        config,
        base_state,
        rotation_axis=axis_vec,
        reference_frame=frames[0] if is_normal_mode else None,
    )
    if bounce_degrees is not None:
        logger.info(
            "Rendering vibration+bounce GIF (%d vib x %d cycles = %d frames, axis=%s, amplitude=%.2f°)",
            n_vib,
            rotations,
            total,
            axis,
            bounce_degrees,
        )
    else:
        logger.info(
            "Rendering vibration+rotation GIF (%d vib x %d rot = %d frames, axis=%s)", n_vib, rotations, total, axis
        )
    pngs = _render_frames(
        ts_graph,
        all_frames,
        config,
        base_state,
        center=center,
        fixed_ncis=fixed_ncis,
        rotation_axis=axis_vec,
        rotation_center=rotation_center,
        rotation_sign=axis_sign,
        bounce_degrees=bounce_degrees,
        frame_label=frame_label,
    )
    _stitch_gif(pngs, output, fps)
    logger.info("Wrote %s", output)


def _render_rotation_gif(
    scene: PreparedScene,
    output: str,
    *,
    surfaces: tuple[BoundSurface, ...] = (),
    n_frames: int = 60,
    fps: int = 10,
    axis: str = "y",
    bounce_degrees: float | None = None,
) -> None:
    """Prepare each rotated scene once, then fit and paint the shared viewport."""
    graph, config, state = scene.model.graph, scene.config, scene.state
    lattice = state.cell_data.lattice if state.cell_data is not None else None
    axis_vec, axis_sign = _rotation_axis(axis, lattice=lattice)
    focused_protein = False
    focus_clip_r: float | None = None
    if state.protein_data is not None:
        from xyzrender.protein_scene import protein_gif_pivot_and_clip

        pivot, focused_protein, focus_clip_r = protein_gif_pivot_and_clip(graph, config, state)
        center = (float(pivot[0]), float(pivot[1]))
    else:
        positions = np.array([data["position"] for _, data in graph.nodes(data=True)], dtype=float)
        # Rotation retains all prepared sites in its pivot, including generated centroids.
        pivot = positions.mean(axis=0)
        frame = {"positions": positions, "symbols": [data["symbol"] for _, data in graph.nodes(data=True)]}
        center = _frame_center([frame], config, state, rotation_axis=axis_vec)

    angles = _rotation_angles(n_frames, sign=axis_sign, bounce_degrees=bounce_degrees)
    if bounce_degrees is not None:
        logger.info("Rendering bounce GIF (%d frames, axis=%s, amplitude=%.2f°)", n_frames, axis, bounce_degrees)
    else:
        logger.info("Rendering rotation GIF (%d frames, axis=%s)", n_frames, axis)
    # Cube-invariant work remains shared; pre-build cropped cubes and DDA tables once in the parent.
    surface_caches = tuple(SurfaceCache() for _ in surfaces)
    for surface, cache in zip(surfaces, surface_caches, strict=True):
        recompute_surface(surface, graph, config, cache, state=state, prime_only=True, legend=scene.legend)
    extra_bounds = prime_surface_rotation_bounds(surfaces, pivot, surface_caches, clip_radius=focus_clip_r)
    if focused_protein:
        extra_bounds = None
    worker_surfaces = surfaces
    if any(s.cube is not None for s in surfaces):
        from xyzrender.cube_surfaces import prepare_gif_cube_surface

        worker_surfaces = tuple(
            prepare_gif_cube_surface(s, c) if s.cube is not None else s
            for s, c in zip(surfaces, surface_caches, strict=True)
        )
    shared_surfaces = (worker_surfaces, surface_caches) if worker_surfaces else None
    shared_proteins: tuple[Any, tuple[Any, ...]] | None = None
    template_overlay_meta: list[tuple[Any, Any]] = []
    template_state = state
    if state.protein_data is not None or state.overlay_proteins:
        shared_proteins = (state.protein_data, tuple(p for p, _, _ in state.overlay_proteins))
        template_overlay_meta = [(ov_pose, ov_cfg) for _, ov_pose, ov_cfg in state.overlay_proteins]
        # Strip immutable ProteinData from the template SceneState so per-frame
        # deepcopies and spool pickles never serialize full macromolecular coordinates.
        template_state = copy.copy(state)
        template_state.protein_data = None
        template_state.overlay_proteins = []
    worker = partial(
        _render_rot_frame,
        scene=drawing_scene(graph, config, scene.legend, template_state),
        rotation_axis=axis_vec,
        rotation_center=pivot,
        overlay_meta=template_overlay_meta,
    )
    items = ((idx, float(angle)) for idx, angle in enumerate(angles))
    pngs = _parallel_render(
        worker,
        items,
        n_frames,
        center=center,
        extra_bounds=extra_bounds,
        shared_proteins=shared_proteins,
        shared_surfaces=shared_surfaces,
    )
    _stitch_gif(pngs, output, fps)
    logger.info("Wrote %s", output)


def render_trajectory_gif(
    frames: list[dict],
    config: RenderConfig,
    output: str,
    *,
    state: SceneState | None = None,
    charge: int = 0,
    multiplicity: int | None = None,
    fps: int = 10,
    reference_graph: nx.Graph | None = None,
    reference_frame: int = 0,
    annotation_graph: nx.Graph | None = None,
    detect_nci: bool | str | list[str] = False,
    axis: str | None = None,
    kekule: bool = False,
    trj_bonds: bool = False,
    _source_pose: RigidTransform | None = None,
) -> None:
    """Render optimization/trajectory path as an animated GIF.

    Builds the molecular graph once from the last frame (optimized geometry)
    to get correct bond orders, then updates positions per frame.
    If ``trj_bonds`` is True, builds a fresh graph for every frame so
    that changing connectivity (e.g. NEB-TS MEPs) is shown correctly.
    If ``reference_graph`` is provided, all frames are rotated using the
    matching ``reference_frame`` as the un-oriented source. ``annotation_graph``
    copies TS/NCI edge attributes without requesting orientation.
    If ``detect_nci`` is enabled, NCI interactions are re-detected per frame
    using xyzgraph's NCIAnalyzer (topology built once, geometry per frame).
    A string or list limits detection to the selected NCI types or groups.
    If ``axis`` is provided, the molecule rotates 360° around that axis
    over the course of the trajectory. Frames with differing atom counts
    always get a fresh graph per frame, regardless of ``trj_bonds``.
    """
    from xyzrender.nci_filter import resolve_nci_types

    selected_nci_types = resolve_nci_types(detect_nci) if detect_nci else frozenset()

    from xyzrender.parsers import MolData
    from xyzrender.readers import build_source
    from xyzrender.types import SourceInput

    validate_cmap_selection(atom=config.atom_cmap is not None, bond=config.bond_cmap is not None)
    if not 0 <= reference_frame < len(frames):
        msg = f"Trajectory reference frame {reference_frame} is out of range for {len(frames)} frames"
        raise ValueError(msg)
    annotations = annotation_graph if annotation_graph is not None else reference_graph
    frames = [dict(frame) for frame in frames]
    for frame in frames:
        if frame.get("_source") is None:
            positions = np.asarray(frame["positions"], dtype=float)
            if (pose := frame.get("_pose")) is not None:
                positions = pose.inverse().points(positions)
            atoms = list(zip(frame["symbols"], [tuple(p) for p in positions], strict=True))
            frame["_source"] = SourceInput(
                MolData(atoms, bonds=None), charge=charge, multiplicity=multiplicity, kekule=kekule
            )
    if not detect_nci:
        selected_nci_types = frames[reference_frame]["_source"].nci_types
        detect_nci = selected_nci_types is None or bool(selected_nci_types)
    chemistry = frames[-1]["_source"].chemistry
    if not trj_bonds and any(frame["_source"].chemistry != chemistry for frame in frames):
        logger.info("Binding trajectory chemistry per frame: ordered atom identities or source policy differs")
        trj_bonds = True

    graph = None
    # The last physical source owns fixed chemistry; rebuilding admits each source.
    for frame in frames if trj_bonds else frames[-1:]:
        graph = build_source(frame["_source"])
        if annotations is not None:
            _copy_ts_nci_attrs(graph, annotations)
        capture_hydrogen_visibility(graph, config)
        if trj_bonds:
            frame["graph"] = graph
    assert graph is not None  # reference-frame admission guarantees a physical source
    if trj_bonds:
        bond_counts = [f["graph"].number_of_edges() for f in frames]
        logger.info(
            "Per-frame bonds: rebuilt %d graphs (bonds: %d..%d, last=%d)",
            len(frames),
            min(bond_counts),
            max(bond_counts),
            bond_counts[-1],
        )

    # NCI: build analyzer once from the fixed topology, or rebuild per frame
    # when bonds change (trj_bonds) since π-systems / sites / pair list depend
    # on the graph.
    nci_analyzer = None
    if detect_nci and not trj_bonds:
        from xyzgraph.nci import NCIAnalyzer

        nci_analyzer = NCIAnalyzer(graph)

    reference_pose = _source_pose or RigidTransform(np.eye(3), np.zeros(3), np.zeros(3))
    config, base_state = canonical_frame_scene(config, state if state is not None else SceneState(), reference_pose)
    retain_view = _source_pose is not None and not config.auto_orient

    # The shared resolver chooses the view; trajectory owns its center policy.
    source = frames[reference_frame]
    orientation = resolve_frame_rotation(
        list(zip(source["symbols"], [tuple(point) for point in source["positions"]], strict=True)),
        np.array(frames[0]["positions"]),
        reference_graph=reference_graph,
        known_rotation=reference_pose.rotation if _source_pose is not None else None,
        auto_orient=config.auto_orient,
    )
    recenter = reference_graph is None and not retain_view
    if orientation is not None:
        frames = _transform_frames(frames, orientation, recenter=recenter)
    config.auto_orient = False

    axis_vec = None
    axis_sign = 1.0
    if axis:
        axis_vec, axis_sign = _rotation_axis(axis, lattice=None)

    # Fixed viewport across all frames so every PNG has identical dimensions
    center = _frame_center(frames, config, base_state, rotation_axis=axis_vec)

    logger.info("Rendering trajectory GIF (%d frames%s)", len(frames), f", axis={axis}" if axis else "")
    pngs = _render_frames(
        graph,
        frames,
        config,
        base_state,
        center=center,
        nci_analyzer=nci_analyzer,
        detect_nci_per_frame=bool(detect_nci and trj_bonds),
        nci_types=selected_nci_types,
        rotation_axis=axis_vec,
        rotation_sign=axis_sign,
    )
    _stitch_gif(pngs, output, fps)
    logger.info("Wrote %s", output)


def _render_diffuse_gif(
    scene: PreparedScene,
    output: str,
    *,
    n_frames: int = 60,
    noise: float = 0.3,
    bonds: str = "fade",
    reverse: bool = True,
    fps: int = 10,
    rotation_axis: str | None = None,
    rotation_degrees: float = 360.0,
    anchor: set[int] | None = None,
) -> None:
    """Animate fixed prepared appearance, preserving source bond fading."""
    import networkx as nx

    from xyzrender.diffuse import diffuse_frames

    drawing = drawing_scene(scene.model.graph, scene.config, scene.legend, scene.state)
    graph, config, state = drawing.graph, drawing.config, drawing.state
    fade_graph = nx.subgraph_view(
        graph,
        filter_edge=lambda first, second: not graph.edges[first, second][BOND_APPEARANCE].display_only,
    )
    frames = diffuse_frames(
        fade_graph,
        n_frames=n_frames,
        noise=noise,
        bonds=bonds,
        reverse=reverse,
        anchor=anchor,
    )

    axis_vec = None
    axis_sign = 1.0
    if rotation_axis:
        lattice = state.cell_data.lattice if state.cell_data is not None else None
        axis_vec, axis_sign = _rotation_axis(rotation_axis, lattice=lattice)

    center = _frame_center(frames, config, state, rotation_axis=axis_vec)

    logger.info("Rendering diffuse GIF (%d frames%s)", len(frames), f", axis={rotation_axis}" if rotation_axis else "")
    angles = _rotation_angles(len(frames), sign=axis_sign, degrees=rotation_degrees) if axis_vec is not None else None
    worker = partial(
        _render_diffuse_frame,
        scene=drawing,
        rotation_axis=axis_vec,
    )
    items = ((idx, frame, None if angles is None else float(angles[idx])) for idx, frame in enumerate(frames))
    pngs = _parallel_render(worker, items, len(frames), center=center)
    _stitch_gif(pngs, output, fps)
    logger.info("Wrote %s", output)


def _frame_cell(frame: dict, state: SceneState) -> CellData | None:
    """Own the active source/common cell and carry it through known frame motion."""
    source = frame.get("_source")
    cell = copy.deepcopy(source.cell_data if source is not None and source.cell_data is not None else state.cell_data)
    if cell is not None and (pose := frame.get("_pose")) is not None:
        pose.apply_cell(cell)
    return cell


def _frame_config(
    graph: nx.Graph,
    frame: dict,
    config: RenderConfig,
    state: SceneState,
) -> tuple[RenderConfig, SceneState]:
    """Own one frame's cell and fixed companions in its recorded initial view."""
    result = copy.copy(config)
    frame_state = copy.copy(state)
    cell = _frame_cell(frame, state)
    if cell is not None:
        graph.graph.update(lattice=cell.lattice, lattice_origin=cell.cell_origin)
    else:
        graph.graph.pop("lattice", None)
        graph.graph.pop("lattice_origin", None)
    frame_state.cell_data = cell
    if result.vectors:
        result.vectors = remap_vector_hosts(result.vectors, {node: node for node in graph})
    if (pose := frame.get("_pose")) is not None:
        apply_companion_pose(result, pose, state=frame_state)
    return result, frame_state


def _frame_center(
    frames: list[dict],
    config: RenderConfig,
    state: SceneState,
    rotation_axis: np.ndarray | None = None,
    reference_frame: dict | None = None,
) -> tuple[float, float]:
    """Retain mode centering independently of the prepared scene footprint.

    Rotation uses the mean physical/reference positions. Unrotated frames use
    their physical/cell box midpoint, unless a normal-mode reference owns it.
    """
    if reference_frame is None:
        positions = [np.asarray(frame["positions"], dtype=float) for frame in frames]
        if rotation_axis is None and config.show_cell:
            for frame in frames:
                if (cell := _frame_cell(frame, state)) is not None:
                    positions.append(cell.cell_origin + np.array(list(product((0, 1), repeat=3))) @ cell.lattice)
        points = np.vstack(positions)
    else:
        points = np.asarray(reference_frame["positions"], dtype=float)
    if rotation_axis is not None:
        center = points.mean(axis=0)[:2]
    else:
        xy = points[:, :2]
        center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    return float(center[0]), float(center[1])


def _render_rot_frame(
    idx_angle: tuple[int, float],
    *,
    scene: DrawingScene,
    rotation_axis: np.ndarray,
    rotation_center: np.ndarray,
    surfaces: tuple[BoundSurface, ...] = (),
    surface_caches: tuple[SurfaceCache, ...] = (),
    spool_dir: str,
    overlay_meta: list[tuple[Any, Any]] = [],  # noqa: B006
) -> tuple[int, tuple[np.ndarray, np.ndarray]]:
    """Prepare one owned rotation task; worker-shared inputs are never mutated."""
    idx, angle = idx_angle
    frame_scene = copy.deepcopy(scene)
    shared_surfaces = _POOL_SHARED_SURFACES.get()
    if shared_surfaces is not None:
        surfaces, surface_caches = shared_surfaces
    shared_proteins = _POOL_SHARED_PROTEINS.get()
    if shared_proteins is not None:
        shared_prot, shared_ov_prots = shared_proteins
        frame_scene.state.protein_data = shared_prot
        frame_scene.state.overlay_proteins = [
            (ov_prot, ov_pose, ov_cfg) for ov_prot, (ov_pose, ov_cfg) in zip(shared_ov_prots, overlay_meta, strict=True)
        ]
    return _prepare_frame(
        idx,
        frame_scene,
        spool_dir=spool_dir,
        rotation_axis=rotation_axis,
        angle=angle,
        rotation_center=rotation_center,
        surfaces=surfaces,
        surface_caches=surface_caches,
    )


def _collect_jobs(pool, worker, items, total: int):
    """Collect small indexed results, preserving process or inline isolation."""
    from concurrent.futures import as_completed

    results: list = [None] * total
    if pool is None:
        for completed, item in enumerate(items, 1):
            idx, value = worker(copy.deepcopy(item))
            results[idx] = value
            _progress(completed, total)
    else:
        futures = [pool.submit(worker, item) for item in items]
        for completed, future in enumerate(as_completed(futures), 1):
            idx, value = future.result()
            results[idx] = value
            _progress(completed, total)
    return results


_POOL_WORKER_FN: ContextVar[Callable | None] = ContextVar("_POOL_WORKER_FN", default=None)
_POOL_SHARED_PROTEINS: ContextVar[tuple[Any, tuple[Any, ...]] | None] = ContextVar(
    "_POOL_SHARED_PROTEINS", default=None
)
_POOL_SHARED_SURFACES: ContextVar[tuple[tuple[BoundSurface, ...], tuple[SurfaceCache, ...]] | None] = ContextVar(
    "_POOL_SHARED_SURFACES", default=None
)


def _init_pool_worker(
    fn: Callable | None,
    shared_proteins: tuple[Any, tuple[Any, ...]] | None = None,
    shared_surfaces: tuple[tuple[BoundSurface, ...], tuple[SurfaceCache, ...]] | None = None,
) -> None:
    """Install the per-pool frame worker and OS-shared read-only protein/surface assets."""
    _POOL_WORKER_FN.set(fn)
    _POOL_SHARED_PROTEINS.set(shared_proteins)
    _POOL_SHARED_SURFACES.set(
        _restore_shared_surfaces(shared_surfaces[0], shared_surfaces[1]) if shared_surfaces is not None else None
    )


def _run_pool_worker(item):
    worker_fn = _POOL_WORKER_FN.get()
    assert worker_fn is not None
    return worker_fn(item)


def _parallel_render(
    worker,
    items,
    total: int,
    *,
    center: tuple[float, float],
    extra_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    frame_label: str | None = None,
    shared_proteins: tuple[Any, tuple[Any, ...]] | None = None,
    shared_surfaces: tuple[tuple[BoundSurface, ...], tuple[SurfaceCache, ...]] | None = None,
    mmap_threshold: int | None = None,
) -> list[bytes]:
    """Spool prepared scenes, fit their footprints, then paint with one pool.

    Preparation returns only bounds; graph/contour payloads stay in temporary
    files until their paint task consumes them. Installing *worker*,
    *shared_proteins*, and memory-mapped *shared_surfaces* via the pool
    initializer shares one OS page-cache copy of large volumetric arrays across
    all workers identically on ``fork``, ``forkserver``, and ``spawn``.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    start_method = multiprocessing.get_start_method()
    main_path = getattr(sys.modules["__main__"], "__file__", None)
    inline = start_method in ("spawn", "forkserver") and main_path and not Path(main_path).is_file()
    n_workers = min(total, multiprocessing.cpu_count()) or 1
    with TemporaryDirectory(prefix="xyzrender-frames-") as spool_dir:
        bound_worker = partial(worker, spool_dir=spool_dir)
        pool_surfaces = (
            _spill_shared_surfaces(shared_surfaces[0], shared_surfaces[1], Path(spool_dir), threshold=mmap_threshold)
            if (not inline and shared_surfaces is not None)
            else shared_surfaces
        )
        pool = (
            None
            if inline
            else ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_pool_worker,
                initargs=(bound_worker, shared_proteins, pool_surfaces),
            )
        )
        # Context-local bindings keep inline/hooked execution thread-safe and release references on exit.
        tok_worker = _POOL_WORKER_FN.set(bound_worker)
        tok_proteins = _POOL_SHARED_PROTEINS.set(shared_proteins)
        tok_surfaces = _POOL_SHARED_SURFACES.set(shared_surfaces)
        try:
            bounds = _collect_jobs(pool, bound_worker if pool is None else _run_pool_worker, items, total)
            span, center_xy = animation_viewport(bounds, center, extra_bounds=extra_bounds)
            painter = partial(_paint_frame, spool_dir=spool_dir, span=span, center=center_xy, frame_label=frame_label)
            return _collect_jobs(pool, painter, range(total), total)
        finally:
            _POOL_WORKER_FN.reset(tok_worker)
            _POOL_SHARED_PROTEINS.reset(tok_proteins)
            _POOL_SHARED_SURFACES.reset(tok_surfaces)
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)


def _paint_frame(
    idx: int,
    *,
    spool_dir: str,
    span: float,
    center: tuple[float, float],
    frame_label: str | None,
) -> tuple[int, bytes]:
    """Paint the prepared scene with the fitted camera; no scientific work."""
    with (Path(spool_dir) / f"{idx}.pickle").open("rb") as source:
        loaded = pickle.load(source)
    if isinstance(loaded, tuple):
        scene, overlay_meta = loaded
        shared_proteins = _POOL_SHARED_PROTEINS.get()
        assert shared_proteins is not None
        shared_prot, shared_ov_prots = shared_proteins
        scene.state.protein_data = shared_prot
        scene.state.overlay_proteins = [
            (ov_prot, ov_pose, ov_cfg) for ov_prot, (ov_pose, ov_cfg) in zip(shared_ov_prots, overlay_meta, strict=True)
        ]
    else:
        scene = loaded
    scene.config.fixed_span = span
    scene.config.fixed_center = center
    scene.config.auto_orient = False
    svg = _paint_svg(scene, _log=False, _unique_ids=False)
    png = svg_to_png_bytes(svg, size=scene.config.canvas_size, fit_viewbox=True)
    if frame_label is not None:
        png = _add_png_label(png, frame_label, scene.config)
    return idx, png


def _prepare_frame(
    idx: int,
    scene: DrawingScene,
    *,
    spool_dir: str,
    rotation_axis: np.ndarray | None,
    angle: float | None,
    rotation_center: np.ndarray,
    surfaces: tuple[BoundSurface, ...] = (),
    surface_caches: tuple[SurfaceCache, ...] = (),
) -> tuple[int, tuple[np.ndarray, np.ndarray]]:
    """Move, finish surfaces and measure one scene, then store that exact scene."""
    pose = None
    if rotation_axis is not None and angle is not None:
        pose = RigidTransform(_axis_angle_matrix(rotation_axis, angle), rotation_center, rotation_center)
        apply_frame_pose(scene, pose)
    if any(isinstance(s.params, (SurfParams, VoidParams)) for s in surfaces):
        scene.state.mol_surfaces = []
    for surface, cache in zip(surfaces, surface_caches, strict=True):
        moved = surface if pose is None else replace(surface, pose=surface.pose.then(pose))
        recompute_surface(moved, scene.graph, scene.config, cache, state=scene.state, legend=scene.legend)
    bounds = scene_bounds(scene, rotation_axis=rotation_axis, rotation_center=rotation_center)
    if _POOL_SHARED_PROTEINS.get() is not None:
        overlay_meta = [(ov_pose, ov_cfg) for _, ov_pose, ov_cfg in scene.state.overlay_proteins]
        scene.state.protein_data = None
        scene.state.overlay_proteins = []
        payload: Any = (scene, overlay_meta)
    else:
        payload = scene
    with (Path(spool_dir) / f"{idx}.pickle").open("wb") as target:
        pickle.dump(payload, target, protocol=pickle.HIGHEST_PROTOCOL)
    return idx, bounds


def _render_diffuse_frame(
    idx_frame_angle: tuple[int, dict, float | None],
    *,
    scene: DrawingScene,
    rotation_axis: np.ndarray | None,
    spool_dir: str,
) -> tuple[int, tuple[np.ndarray, np.ndarray]]:
    """Move fixed appearance, changing only declared diffuse bond opacity."""
    idx, frame, angle = idx_frame_angle
    scene = copy.deepcopy(scene)
    graph, frame_config = scene.graph, scene.config
    positions = np.asarray(frame["positions"], dtype=float)
    for node, position in zip(graph, positions, strict=True):
        graph.nodes[node]["position"] = tuple(position)
    opacities = frame["bond_opacities"]
    for first, second, edge in graph.edges(data=True):
        opacity = opacities.get((first, second))
        if opacity is not None:
            bond = edge[BOND_APPEARANCE]
            edge[BOND_APPEARANCE] = replace(bond, opacity=min(bond.opacity, opacity))
    if "hull_opacity_factor" in frame and frame_config.show_convex_hull:
        frame_config.hull_opacity = frame_config.hull_opacity * frame["hull_opacity_factor"]
    return _prepare_frame(
        idx,
        scene,
        rotation_axis=rotation_axis,
        spool_dir=spool_dir,
        angle=angle,
        rotation_center=positions.mean(axis=0),
    )


def _render_traj_frame(
    idx_frame_angle: tuple[int, dict, float | None],
    graph: "nx.Graph",
    config: "RenderConfig",
    state: "SceneState",
    nci_analyzer: "NCIAnalyzer | None",
    fixed_ncis: list | None,
    detect_nci_per_frame: bool,
    nci_types: frozenset[str] | None,
    rotation_axis: np.ndarray | None,
    spool_dir: str,
    rotation_center: np.ndarray | None = None,
) -> tuple[int, tuple[np.ndarray, np.ndarray]]:
    """Prepare and store one trajectory/vibration scene with its footprint."""
    if nci_analyzer is not None or fixed_ncis is not None or detect_nci_per_frame:
        from xyzgraph.nci import build_nci_graph

    idx, frame, angle = idx_frame_angle
    # Use per-frame graph when available (trj_bonds mode), otherwise an owned copy of shared graph.
    graph = copy.deepcopy(frame["graph"]) if "graph" in frame else copy.deepcopy(graph)
    config = copy.deepcopy(config)
    state = copy.deepcopy(state)
    positions = frame["positions"]
    for i, (x, y, z) in enumerate(positions):
        graph.nodes[i]["position"] = (float(x), float(y), float(z))

    frame_config, frame_state = _frame_config(graph, frame, config, state)

    if detect_nci_per_frame:
        from xyzgraph.nci import NCIAnalyzer

        nci_analyzer = NCIAnalyzer(graph)
    if nci_analyzer is not None:
        from xyzrender.nci_filter import _filter_nci_types

        ncis = _filter_nci_types(nci_analyzer.detect(np.array(positions)), nci_types)
        render_graph = build_nci_graph(graph, ncis)
    elif fixed_ncis is not None:
        render_graph = build_nci_graph(graph, fixed_ncis)
    else:
        render_graph = graph

    frame_config.annotations = remap_annotations(frame_config.annotations, {node: node for node in render_graph})
    legend = bind_appearance(render_graph, frame_config)
    scene = drawing_scene(render_graph, frame_config, legend, frame_state)
    # Generated NCI centroids do not change the physical frame pivot.
    center = np.asarray(positions, dtype=float).mean(axis=0) if rotation_center is None else rotation_center
    return _prepare_frame(
        idx,
        scene,
        rotation_axis=rotation_axis,
        spool_dir=spool_dir,
        angle=angle,
        rotation_center=center,
    )


def _render_frames(
    graph: nx.Graph,
    frames: list[dict],
    config: RenderConfig,
    state: SceneState,
    *,
    center: tuple[float, float],
    nci_analyzer: NCIAnalyzer | None = None,
    fixed_ncis: list | None = None,
    detect_nci_per_frame: bool = False,
    nci_types: frozenset[str] | None = None,
    rotation_axis: np.ndarray | None = None,
    rotation_center: np.ndarray | None = None,
    rotation_sign: float = 1.0,
    rotation_degrees: float = 360.0,
    bounce_degrees: float | None = None,
    frame_label: str | None = None,
) -> list[bytes]:
    """Render each trajectory frame to PNG, keeping graph topology fixed.

    If *nci_analyzer* is provided, NCI interactions are re-detected per
    frame and the graph is decorated with the frame-specific NCI edges.
    If *fixed_ncis* is provided, the same NCI set is applied to every frame
    (centroids recomputed from current atom positions each frame).
    If *detect_nci_per_frame* is True, a fresh ``NCIAnalyzer`` is built
    inside each worker from ``frame["graph"]`` (trj_bonds + detect_nci).
    *nci_types* is admitted canonical intent: ``None`` selects all types;
    a frozenset filters detections before graph decoration.
    If *rotation_axis* is provided, each frame is incrementally rotated
    around that axis over *rotation_degrees* (default 360°), or, when
    *bounce_degrees* is set, oscillates sinusoidally between ±bounce_degrees
    over the full frame range.
    *rotation_center* fixes the pivot across all frames; when omitted, each
    frame rotates about its own centroid. Normal modes pass their equilibrium
    center, while trajectories retain their per-frame centering.
    If any frame dict carries a ``"graph"`` key (trj_bonds mode), that
    per-frame graph is used instead of the shared *graph*.
    """
    total = len(frames)
    angles = (
        _rotation_angles(total, sign=rotation_sign, degrees=rotation_degrees, bounce_degrees=bounce_degrees)
        if rotation_axis is not None
        else None
    )
    worker = partial(
        _render_traj_frame,
        graph=graph,
        config=config,
        state=state,
        nci_analyzer=nci_analyzer,
        fixed_ncis=fixed_ncis,
        detect_nci_per_frame=detect_nci_per_frame,
        nci_types=nci_types,
        rotation_axis=rotation_axis,
        rotation_center=rotation_center,
    )
    items = ((idx, frame, None if angles is None else float(angles[idx])) for idx, frame in enumerate(frames))
    return _parallel_render(worker, items, total, center=center, frame_label=frame_label)


def _stitch_gif(pngs: list[bytes], output: str, fps: int) -> None:
    """Stitch PNG frames into an animated GIF."""
    try:
        from PIL import Image
    except ImportError:
        msg = "GIF generation requires Pillow"
        raise ImportError(msg) from None

    if not pngs:
        msg = "Cannot write GIF: no frames were rendered"
        raise ValueError(msg)

    duration = int(1000 / fps)
    logger.debug("Stitching %d frames at %d fps (%d ms/frame)", len(pngs), fps, duration)

    def _rgba_frame(png_data: bytes):
        with Image.open(BytesIO(png_data)) as im:
            return im.convert("RGBA")

    with _rgba_frame(pngs[0]) as first_rgba:
        first_rgba.save(
            output,
            save_all=True,
            append_images=(_rgba_frame(p) for p in pngs[1:]),
            duration=duration,
            loop=0,
            disposal=2,
        )
