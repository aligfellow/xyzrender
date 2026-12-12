"""GIF animation generation for xyzrender."""

from __future__ import annotations

import copy
import logging
import pickle
import sys
from dataclasses import replace
from functools import lru_cache, partial
from html import escape
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

import numpy as np

from xyzrender.align import (
    ROTATION_VIEW,
    apply_companion_pose,
    canonical_frame_config,
    prepare_view,
    resolve_frame_rotation,
)
from xyzrender.annotations import bind_annotations, remap_annotations, remap_vector_hosts
from xyzrender.cmap import validate_cmap_selection
from xyzrender.config import bind_appearance, build_render_config, capture_hydrogen_visibility
from xyzrender.export import svg_to_png_bytes
from xyzrender.renderer import (
    DrawingScene,
    _paint_svg,
    animation_viewport,
    apply_frame_pose,
    drawing_scene,
    scene_bounds,
)
from xyzrender.surfaces import BoundSurface, bind_surface, recompute_surface, surface_rotation_bounds
from xyzrender.types import BOND_APPEARANCE, Molecule, PreparedScene
from xyzrender.utils import RigidTransform
from xyzrender.utils import axis_angle_matrix as _axis_angle_matrix

logger = logging.getLogger(__name__)

# A small non-zero margin avoids rendering two bonded atom centres at exactly
# the same point. The limiter otherwise follows the true bond-distance internal
# coordinate, so bending/rotation is not mistaken for bond compression.
_MIN_BONDED_DISTANCE_ANGSTROM = 0.05
_TARGET_ACTIVE_RMS_DISPLACEMENT_ANGSTROM = 0.25
_ACTIVE_DISPLACEMENT_FRACTION = 0.10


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
            msg = (
                f"Crystallographic axis {axis_str!r} requires crystal lattice data (--interface-mode or crystal input)"
            )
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
    from collections.abc import Sequence

    import networkx as nx
    from xyzgraph.nci import NCIAnalyzer

    from xyzrender.cube import CubeData
    from xyzrender.types import CellData, DensParams, MOParams, RenderConfig, VibrationFrames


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
    from xyzrender.export import svg_to_png_exact

    text_attrs = (
        f'x="50%" y="{label_top:.1f}" '
        'font-family="sans-serif" '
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


def render_vibration_gif(
    path: str,
    config: RenderConfig,
    output: str,
    *,
    charge: int = 0,
    multiplicity: int | None = None,
    gif_vib: int | None = None,
    vib_scale: float = 1.0,
    vib_label: bool = False,
    ts_frame: int = 0,
    vib_frames: int | None = None,
    fps: int = 10,
    axis: str | None = None,
    n_frames: int | None = None,
    bounce_degrees: float | None = None,
    reference_graph: nx.Graph | None = None,
    detect_nci: bool | str | list[str] = False,
    auto_detect_ts: bool | None = None,
    labels: Sequence[str | Sequence[str]] | None = None,
    label_file: str | None = None,
    stereo: bool | list[str] = False,
    stereo_style: str = "atom",
) -> None:
    """Render a normal or transition-state vibrational mode as an animated GIF.

    Uses graphRC to generate the trajectory, renders each frame as SVG,
    converts to PNG, and stitches the frames into a GIF.
    Normal modes use ordinary topology. TS animations use graphRC's TS
    identification unless manual TS bonds are configured. ``auto_detect_ts``
    explicitly overrides either default.

    If ``reference_graph`` is provided (e.g. from ``-V`` viewer rotation),
    all frames are rotated to match that orientation.
    If ``detect_nci`` is enabled, NCI interactions are detected once on the
    TS geometry and applied to every frame (centroids recomputed per frame).
    A string or list limits detection to the selected NCI types or groups.
    If ``axis`` is provided, the vibration is combined with a rotation
    around that axis (``n_frames`` controls total frames). When
    ``bounce_degrees`` is also set, the rotation oscillates sinusoidally
    between ±``bounce_degrees`` over the full frame range instead of a
    linear 360° sweep.
    """
    from xyzrender.readers import load_vibration_source

    validate_cmap_selection(atom=config.atom_cmap is not None, bond=config.bond_cmap is not None)
    if auto_detect_ts is None:
        auto_detect_ts = gif_vib is None and not config.ts_bonds
    mol = load_vibration_source(
        path,
        charge=charge,
        multiplicity=multiplicity,
        mode=gif_vib if gif_vib is not None else 0,
        ts_frame=ts_frame,
        n_frames=vib_frames,
        analyse=auto_detect_ts,
    )
    _render_vibration_gif(
        mol,
        config,
        output,
        gif_vib=gif_vib,
        vib_scale=vib_scale,
        vib_label=vib_label,
        fps=fps,
        axis=axis,
        n_frames=n_frames,
        bounce_degrees=bounce_degrees,
        reference_graph=reference_graph,
        detect_nci=detect_nci,
        labels=labels,
        label_file=label_file,
        stereo=stereo,
        stereo_style=stereo_style,
    )


def _render_vibration_gif(
    mol: Molecule,
    config: RenderConfig,
    output: str,
    *,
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
    config = canonical_frame_config(config, reference_pose)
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
        center = _frame_center(frames, config, reference_frame=frames[0] if is_normal_mode else None)

        # graphRC's frames are already a full oscillation cycle — just loop
        logger.info("Rendering vibration GIF (%d frames)", len(frames))
        pngs = _render_frames(ts_graph, frames, config, center=center, fixed_ncis=fixed_ncis, frame_label=frame_label)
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


def _initial_surface_pose(cube: CubeData | None, graph: nx.Graph) -> RigidTransform | None:
    """Adapt legacy graph-only surface input once, before controlled motion."""
    from xyzrender.utils import align_cube_to_atoms

    if cube is None:
        return None
    rotation, source, target = align_cube_to_atoms(cube, graph)
    return RigidTransform(np.eye(3) if rotation is None else rotation, source, target)


def render_rotation_gif(
    graph: nx.Graph,
    config: RenderConfig,
    output: str,
    *,
    n_frames: int = 60,
    fps: int = 10,
    axis: str = "y",
    bounce_degrees: float | None = None,
    mo_params: MOParams | None = None,
    mo_cube: CubeData | None = None,
    dens_params: DensParams | None = None,
    dens_cube: CubeData | None = None,
    _surface_pose: RigidTransform | None = None,
) -> None:
    """Render a rotation animation as a GIF.

    Rotates the molecule around the given axis. By default sweeps a full
    360°; if *bounce_degrees* is given, oscillates sinusoidally between
    ±bounce_degrees instead (0° → +DEG → 0° → -DEG → 0°).
    Uses a fixed viewport (bounding sphere) so the molecule doesn't
    appear to zoom or shift during the animation.

    If *mo_params* and *mo_cube* are provided, MO contours are recomputed
    for each frame to match the rotation.
    If *dens_params* and *dens_cube* are provided, density contours are
    recomputed for each frame to match the rotation.

    The supplied graph and config remain unchanged. Automatic orientation
    applies to owned geometry; read-only surface data stays shared.
    """
    validate_cmap_selection(atom=config.atom_cmap is not None, bond=config.bond_cmap is not None)
    # Graph-only callers register external volumes at this input edge. API
    # consumers call the prepared implementation with retained source poses.
    mo_pose = _surface_pose if _surface_pose is not None else _initial_surface_pose(mo_cube, graph)
    dens_pose = (
        _surface_pose
        if _surface_pose is not None
        else mo_pose
        if dens_cube is mo_cube
        else _initial_surface_pose(dens_cube, graph)
    )
    owned = build_render_config(config, {})
    model = Molecule(graph=copy.deepcopy(graph), cell_data=owned.cell_data)
    view = prepare_view(model, owned, ROTATION_VIEW, tilt_degrees=-30.0 if mo_params is not None else None)
    capture_hydrogen_visibility(model.graph, owned)
    legend = bind_appearance(model.graph, owned)
    if view is not None:
        mo_pose = mo_pose.then(view) if mo_pose is not None else None
        dens_pose = dens_pose.then(view) if dens_pose is not None else None
    surfaces = tuple(
        bind_surface(model, cube, owned, params, pose=pose)
        for params, cube, pose in ((mo_params, mo_cube, mo_pose), (dens_params, dens_cube, dens_pose))
        if params is not None and cube is not None
    )
    _render_rotation_gif(
        PreparedScene(model, owned, legend),
        output,
        n_frames=n_frames,
        fps=fps,
        axis=axis,
        bounce_degrees=bounce_degrees,
        surfaces=surfaces,
    )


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
    graph, config = scene.model.graph, scene.config
    positions = np.array([data["position"] for _, data in graph.nodes(data=True)], dtype=float)
    # Rotation retains all prepared sites in its pivot, including generated centroids.
    pivot = positions.mean(axis=0)
    lattice = config.cell_data.lattice if config.cell_data is not None else None
    axis_vec, axis_sign = _rotation_axis(axis, lattice=lattice)
    frame = {"positions": positions, "symbols": [data["symbol"] for _, data in graph.nodes(data=True)]}
    center = _frame_center([frame], config, rotation_axis=axis_vec)

    if bounce_degrees is not None:
        phase = (np.arange(n_frames, dtype=float) / float(n_frames)) * 2.0 * np.pi
        angles = axis_sign * bounce_degrees * np.sin(phase)
        logger.info("Rendering bounce GIF (%d frames, axis=%s, amplitude=%.2f°)", n_frames, axis, bounce_degrees)
    else:
        angles = axis_sign * (360.0 / n_frames) * np.arange(n_frames, dtype=float)
        logger.info("Rendering rotation GIF (%d frames, axis=%s)", n_frames, axis)
    # Cube-invariant work remains shared; each worker computes its contours once.
    surface_caches = tuple({} for _ in surfaces)
    for surface, cache in zip(surfaces, surface_caches, strict=True):
        prime_cfg = copy.copy(config)
        prime_cfg.mol_surfaces = []
        recompute_surface(surface, graph, prime_cfg, cache, prime_only=True)
    extra_bounds = surface_rotation_bounds(surfaces, pivot, surface_caches)
    worker = partial(
        _render_rot_frame,
        scene=drawing_scene(graph, config, scene.legend),
        rotation_axis=axis_vec,
        rotation_center=pivot,
        surfaces=surfaces,
        surface_caches=surface_caches,
    )
    items = ((idx, float(angle)) for idx, angle in enumerate(angles))
    pngs = _parallel_render(worker, items, n_frames, center=center, extra_bounds=extra_bounds)
    _stitch_gif(pngs, output, fps)
    logger.info("Wrote %s", output)


def render_trajectory_gif(
    frames: list[dict],
    config: RenderConfig,
    output: str,
    *,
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
    config = canonical_frame_config(config, reference_pose)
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
    center = _frame_center(frames, config, rotation_axis=axis_vec)

    logger.info("Rendering trajectory GIF (%d frames%s)", len(frames), f", axis={axis}" if axis else "")
    pngs = _render_frames(
        graph,
        frames,
        config,
        center=center,
        nci_analyzer=nci_analyzer,
        detect_nci_per_frame=bool(detect_nci and trj_bonds),
        nci_types=selected_nci_types,
        rotation_axis=axis_vec,
        rotation_sign=axis_sign,
    )
    _stitch_gif(pngs, output, fps)
    logger.info("Wrote %s", output)


def render_diffuse_gif(
    graph: "nx.Graph",
    config: "RenderConfig",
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
    """Render a diffuse/assembly GIF.

    *bonds* controls bond visibility: ``"fade"`` (default) fades
    stretched bonds, ``"show"`` keeps all bonds, ``"hide"`` removes them.

    *rotation_degrees* controls how far the molecule rotates during the
    animation (default 360°). Only used when *rotation_axis* is set.

    The supplied graph and config remain unchanged. Automatic orientation
    applies to owned geometry.
    """
    validate_cmap_selection(atom=config.atom_cmap is not None, bond=config.bond_cmap is not None)
    owned = build_render_config(config, {})
    model = Molecule(graph=copy.deepcopy(graph), cell_data=owned.cell_data)
    prepare_view(model, owned, ROTATION_VIEW)
    owned.vectors = remap_vector_hosts(owned.vectors, {node: node for node in model.graph})
    capture_hydrogen_visibility(model.graph, owned)
    legend = bind_appearance(model.graph, owned)
    _render_diffuse_gif(
        PreparedScene(model, owned, legend),
        output,
        n_frames=n_frames,
        noise=noise,
        bonds=bonds,
        reverse=reverse,
        fps=fps,
        rotation_axis=rotation_axis,
        rotation_degrees=rotation_degrees,
        anchor=anchor,
    )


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

    drawing = drawing_scene(scene.model.graph, scene.config, scene.legend)
    graph, config = drawing.graph, drawing.config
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
        lattice = config.cell_data.lattice if config.cell_data is not None else None
        axis_vec, axis_sign = _rotation_axis(rotation_axis, lattice=lattice)

    center = _frame_center(frames, config, rotation_axis=axis_vec)

    logger.info("Rendering diffuse GIF (%d frames%s)", len(frames), f", axis={rotation_axis}" if rotation_axis else "")
    angles = rotation_degrees / len(frames) * np.arange(len(frames)) if axis_vec is not None else None
    worker = partial(
        _render_diffuse_frame,
        scene=drawing,
        rotation_axis=axis_vec,
    )
    items = (
        (idx, frame, None if angles is None else axis_sign * float(angles[idx])) for idx, frame in enumerate(frames)
    )
    pngs = _parallel_render(worker, items, len(frames), center=center)
    _stitch_gif(pngs, output, fps)
    logger.info("Wrote %s", output)


def _frame_cell(frame: dict, config: RenderConfig) -> CellData | None:
    """Own the active source/common cell and carry it through known frame motion."""
    source = frame.get("_source")
    cell = copy.deepcopy(source.cell_data if source is not None and source.cell_data is not None else config.cell_data)
    if cell is not None and (pose := frame.get("_pose")) is not None:
        pose.apply_cell(cell)
    return cell


def _frame_config(graph: nx.Graph, frame: dict, config: RenderConfig) -> RenderConfig:
    """Own one frame's cell and fixed companions in its recorded initial view."""
    result = copy.copy(config)
    cell = _frame_cell(frame, config)
    if cell is not None:
        graph.graph.update(lattice=cell.lattice, lattice_origin=cell.cell_origin)
    else:
        graph.graph.pop("lattice", None)
        graph.graph.pop("lattice_origin", None)
    result.cell_data = cell
    if result.vectors:
        result.vectors = remap_vector_hosts(result.vectors, {node: node for node in graph})
    if (pose := frame.get("_pose")) is not None:
        apply_companion_pose(result, pose)
    return result


def _frame_center(
    frames: list[dict],
    config: RenderConfig,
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
                if (cell := _frame_cell(frame, config)) is not None:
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
    surfaces: tuple[BoundSurface, ...],
    surface_caches: tuple[dict, ...],
    spool_dir: str,
) -> tuple[int, tuple[np.ndarray, np.ndarray]]:
    """Prepare one owned rotation task; worker-shared inputs are never mutated."""
    idx, angle = idx_angle
    return _prepare_frame(
        idx,
        copy.deepcopy(scene),
        spool_dir=spool_dir,
        rotation_axis=rotation_axis,
        angle=angle,
        rotation_center=rotation_center,
        surfaces=surfaces,
        surface_caches=surface_caches,
    )


def _collect_jobs(pool, worker, items, total: int):
    """Collect small indexed results, preserving process or stdin isolation."""
    from concurrent.futures import as_completed

    results: list = [None] * total
    if pool is None:
        for completed, item in enumerate(items, 1):
            owned_worker, owned_item = copy.deepcopy((worker, item))
            idx, value = owned_worker(owned_item)
            results[idx] = value
            _progress(completed, total)
    else:
        submit_fn = _run_pool_worker if getattr(pool, "bound_worker", None) is worker else worker
        futures = [pool.submit(submit_fn, item) for item in items]
        for completed, future in enumerate(as_completed(futures), 1):
            idx, value = future.result()
            results[idx] = value
            _progress(completed, total)
    return results


_POOL_STATE: list = [None]


def _init_pool_worker(worker) -> None:
    """Bind constant frame-preparation payload once per worker process (avoids Nx IPC pickling)."""
    _POOL_STATE[0] = worker


def _run_pool_worker(item):
    worker = _POOL_STATE[0]
    assert worker is not None
    return worker(item)


def _make_bound_pool(bound_worker, max_workers: int):
    """Create a ProcessPoolExecutor whose workers pre-bind *bound_worker* once via initializer."""
    from concurrent.futures import ProcessPoolExecutor

    class _BoundProcessPool(ProcessPoolExecutor):
        def __init__(self) -> None:
            super().__init__(
                max_workers=max_workers,
                initializer=_init_pool_worker,
                initargs=(bound_worker,),
            )
            self.bound_worker = bound_worker

    return _BoundProcessPool()


def _parallel_render(
    worker,
    items,
    total: int,
    *,
    center: tuple[float, float],
    extra_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    frame_label: str | None = None,
) -> list[bytes]:
    """Spool prepared scenes, fit their footprints, then paint with one pool.

    Preparation returns only bounds; graph/contour payloads stay in temporary
    files until their paint task consumes them. Both phases propagate worker
    failures and complete before the call-owned spool directory is removed.
    """
    import multiprocessing

    start_method = multiprocessing.get_start_method()
    main_path = getattr(sys.modules["__main__"], "__file__", None)
    inline = start_method in ("spawn", "forkserver") and main_path and not Path(main_path).is_file()
    if not inline and start_method == "forkserver":
        # Preload heavy read-only modules once in the clean forkserver daemon so workers
        # skip per-call re-imports without ever forcing unsafe fork() in the parent.
        multiprocessing.set_forkserver_preload(["numpy", "xyzrender.gif", "xyzrender.renderer", "xyzrender.export"])
    n_workers = min(total, multiprocessing.cpu_count()) or 1
    with TemporaryDirectory(prefix="xyzrender-frames-") as spool_dir:
        bound_worker = partial(worker, spool_dir=spool_dir)
        pool = None if inline else _make_bound_pool(bound_worker, n_workers)
        try:
            bounds = _collect_jobs(pool, bound_worker, items, total)
            span, center_xy = animation_viewport(bounds, center, extra_bounds=extra_bounds)
            painter = partial(_paint_frame, spool_dir=spool_dir, span=span, center=center_xy, frame_label=frame_label)
            return _collect_jobs(pool, painter, range(total), total)
        finally:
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
        scene = pickle.load(source)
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
    surface_caches: tuple[dict, ...] = (),
) -> tuple[int, tuple[np.ndarray, np.ndarray]]:
    """Move, finish surfaces and measure one scene, then store that exact scene."""
    pose = None
    if rotation_axis is not None and angle is not None:
        pose = RigidTransform(_axis_angle_matrix(rotation_axis, angle), rotation_center, rotation_center)
        apply_frame_pose(scene, pose)
    for surface, cache in zip(surfaces, surface_caches, strict=True):
        moved = surface if pose is None else replace(surface, pose=surface.pose.then(pose))
        recompute_surface(moved, scene.graph, scene.config, cache)
    bounds = scene_bounds(scene, rotation_axis=rotation_axis, rotation_center=rotation_center)
    with (Path(spool_dir) / f"{idx}.pickle").open("wb") as target:
        pickle.dump(scene, target, protocol=pickle.HIGHEST_PROTOCOL)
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
    positions = frame["positions"]
    for i, (x, y, z) in enumerate(positions):
        graph.nodes[i]["position"] = (float(x), float(y), float(z))

    frame_config = _frame_config(graph, frame, config)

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
    scene = drawing_scene(render_graph, frame_config, legend)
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
    if rotation_axis is None:
        angles = None
    elif bounce_degrees is not None:
        phase = (np.arange(total, dtype=float) / float(total)) * 2.0 * np.pi
        angles = bounce_degrees * np.sin(phase)
    else:
        step = rotation_degrees / total
        angles = step * np.arange(total, dtype=float)
    worker = partial(
        _render_traj_frame,
        graph=graph,
        config=config,
        nci_analyzer=nci_analyzer,
        fixed_ncis=fixed_ncis,
        detect_nci_per_frame=detect_nci_per_frame,
        nci_types=nci_types,
        rotation_axis=rotation_axis,
        rotation_center=rotation_center,
    )
    items = (
        (idx, frame, None if angles is None else rotation_sign * float(angles[idx])) for idx, frame in enumerate(frames)
    )
    return _parallel_render(worker, items, total, center=center, frame_label=frame_label)


def _stitch_gif(pngs: list[bytes], output: str, fps: int) -> None:
    """Stitch PNG frames into an animated GIF.

    Opaque GIFs use a shared 128-colour global palette with dithering disabled
    and dirty-bbox cropping (``disposal=1, optimize=False``) to avoid
    Floyd-Steinberg speckle, palette shimmer, and redundant full-canvas LZW
    encoding.  Transparent GIFs retain RGBA quantization.
    """
    try:
        from PIL import Image
    except ImportError:
        msg = "GIF generation requires Pillow"
        raise ImportError(msg) from None

    if not pngs:
        return

    duration = int(1000 / fps)
    logger.debug("Stitching %d frames at %d fps (%d ms/frame)", len(pngs), fps, duration)

    def _frame_is_opaque(im) -> bool:
        if im.mode == "RGB":
            return True
        if im.mode == "RGBA":
            return im.getchannel("A").getextrema()[0] == 255
        return im.convert("RGBA").getchannel("A").getextrema()[0] == 255

    class _TransparentFrameError(Exception):
        """Internal sentinel to fall back to RGBA GIF when a non-sampled frame has alpha."""

    # Sample up to 6 frames once to check opacity and build the shared global palette
    n_frames = len(pngs)
    n_sample = min(n_frames, 6)
    sample_idxs = [0] if n_sample == 1 else [round(i * (n_frames - 1) / (n_sample - 1)) for i in range(n_sample)]
    all_sampled_opaque = True
    atlas = None
    sw = sh = 0
    for idx, fi in enumerate(sample_idxs):
        with Image.open(BytesIO(pngs[fi])) as im:
            if not _frame_is_opaque(im):
                all_sampled_opaque = False
                break
            rgb = im if im.mode == "RGB" else im.convert("RGB")
            if atlas is None:
                sw, sh = rgb.size
                atlas = Image.new("RGB", (sw, sh * len(sample_idxs)))
            atlas.paste(rgb, (0, idx * sh))

    if all_sampled_opaque and atlas is not None:
        pal_img = atlas.quantize(colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        del atlas
        # Replace FASTOCTREE zero-padded unused slots within the actual palette size so
        # unsampled frames never snap to black while keeping the 7-bit 128-colour GCT/LZW table.
        pal = pal_img.getpalette()
        if pal is not None:
            n_pal = len(pal) // 3
            hist = pal_img.histogram()[:n_pal]
            active_idx = next((idx for idx, count in enumerate(hist) if count > 0), None)
            if active_idx is not None:
                ar, ag, ab = pal[active_idx * 3 : active_idx * 3 + 3]
                if any(count == 0 for count in hist):
                    for idx, count in enumerate(hist):
                        if count == 0:
                            pal[idx * 3 : idx * 3 + 3] = [ar, ag, ab]
                    pal_img.putpalette(pal)

        def _quantize_frame(png_data: bytes):
            with Image.open(BytesIO(png_data)) as im:
                if not _frame_is_opaque(im):
                    raise _TransparentFrameError
                rgb = im if im.mode == "RGB" else im.convert("RGB")
                return rgb.quantize(palette=pal_img, dither=Image.Dither.NONE)

        try:
            first_q = _quantize_frame(pngs[0])
            # disposal=1 + optimize=False crops every opaque frame to its exact dirty bounding box
            # without Pillow's slow Python pixel-transparency pass that fragments LZW runs.
            first_q.save(
                output,
                save_all=True,
                append_images=(_quantize_frame(p) for p in pngs[1:]),
                duration=duration,
                loop=0,
                disposal=1,
                optimize=False,
            )
            return
        except _TransparentFrameError:
            pass

    def _rgba_frame(png_data: bytes):
        with Image.open(BytesIO(png_data)) as im:
            return im.convert("RGBA")

    first_rgba = _rgba_frame(pngs[0])
    first_rgba.save(
        output,
        save_all=True,
        append_images=(_rgba_frame(p) for p in pngs[1:]),
        duration=duration,
        loop=0,
        disposal=2,
    )
