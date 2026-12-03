"""GIF animation generation for xyzrender."""

from __future__ import annotations

import copy
import logging
import sys
from dataclasses import dataclass
from functools import partial
from html import escape
from io import BytesIO
from typing import TYPE_CHECKING

import numpy as np

from xyzrender.export import svg_to_png_bytes
from xyzrender.renderer import render_svg
from xyzrender.utils import kabsch_rotation, pca_matrix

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


def _rotation_axis(axis_str: str, lattice: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Convert axis string to (unit_axis_vector, sign).

    Returns a unit vector defining the rotation axis and a sign (+1/-1)
    for direction. Uses true axis-angle rotation (Rodrigues), not Euler angles.

    Single axes: ``x`` → (1,0,0), ``y`` → (0,1,0), ``z`` → (0,0,1).
    Diagonal axes: ``xy`` → (1,1,0)/sqrt(2), a 45-degree axis between x and y.
    Reversed diagonals: ``yx`` → (1,-1,0)/sqrt(2), the other 45-degree diagonal.
    The ``-`` prefix reverses the rotation direction.

    Crystallographic hkl: a 3-digit string such as ``111``, ``110``, ``001``
    converts Miller indices to a Cartesian axis using the lattice vectors
    (requires *lattice* to be provided).  Only single-digit Miller indices
    (0-9) per component are supported.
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


def _orient_frames(frames: list[dict], vt: np.ndarray, center: np.ndarray | None = None) -> list[dict]:
    """Apply a fixed PCA rotation to all frames."""
    oriented = []
    for frame in frames:
        pos = np.array(frame["positions"])
        frame_center = pos.mean(axis=0) if center is None else center
        centered = pos - frame_center
        new_frame = {
            "symbols": frame["symbols"],
            "positions": (centered @ vt.T).tolist(),
        }
        if "graph" in frame:
            new_frame["graph"] = frame["graph"]
        if "bond_opacities" in frame:
            new_frame["bond_opacities"] = frame["bond_opacities"]
        if "hull_opacity_factor" in frame:
            new_frame["hull_opacity_factor"] = frame["hull_opacity_factor"]
        oriented.append(new_frame)
    return oriented


def _orient_graph(graph, vt: np.ndarray, cell_data=None, center: np.ndarray | None = None) -> None:
    """Apply PCA rotation to graph node positions in-place.

    When *cell_data* is given, the lattice and cell origin on it are also
    rotated so the canonical (cfg-stored) lattice stays in sync with
    ``graph.graph['lattice']`` — same invariant as :meth:`Molecule.orient`.
    """
    nodes = list(graph.nodes())
    pos = np.array([graph.nodes[n]["position"] for n in nodes])
    centroid = pos.mean(axis=0) if center is None else center
    rotated = (pos - centroid) @ vt.T
    for i, nid in enumerate(nodes):
        graph.nodes[nid]["position"] = tuple(rotated[i].tolist())
    if "lattice" in graph.graph:
        lat = np.array(graph.graph["lattice"], dtype=float)
        new_lat = lat @ vt.T
        graph.graph["lattice"] = new_lat
        origin = np.array(graph.graph.get("lattice_origin", np.zeros(3)), dtype=float)
        new_origin = vt @ (origin - centroid)  # new centroid = 0 (Option A)
        graph.graph["lattice_origin"] = new_origin
        if cell_data is not None:
            cell_data.lattice = new_lat
            cell_data.cell_origin = new_origin


if TYPE_CHECKING:
    import networkx as nx
    from xyzgraph.nci import NCIAnalyzer

    from xyzrender.cube import CubeData
    from xyzrender.types import DensParams, MOParams, RenderConfig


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


def _add_png_label(png_data: bytes, label: str, config: "RenderConfig") -> bytes:
    """Add a separate label header, preserving the complete rendered frame."""
    import cairosvg
    from PIL import Image

    image = Image.open(BytesIO(png_data)).convert("RGBA")
    font_size, stroke_width, label_top = _frequency_label_layout(config)
    header_height = int(np.ceil(label_top + font_size + stroke_width + 4))
    text_attrs = (
        f'x="50%" y="{label_top:.1f}" '
        'font-family="sans-serif" '
        f'font-size="{font_size}px" text-anchor="middle" dominant-baseline="hanging"'
    )
    label_text = escape(label)
    label_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{image.width}" height="{header_height}">'
        f'<text {text_attrs} fill="none" stroke="{config.background or "#ffffff"}" '
        f'stroke-width="{stroke_width}" stroke-linejoin="round">{label_text}</text>'
        f'<text {text_attrs} fill="{config.label_color}">{label_text}</text></svg>'
    )
    overlay_data = cairosvg.svg2png(
        bytestring=label_svg.encode(),
        output_width=image.width,
        output_height=header_height,
    )
    overlay = Image.open(BytesIO(overlay_data)).convert("RGBA")
    header = Image.new("RGBA", (image.width, header_height), config.background or (0, 0, 0, 0))
    header.alpha_composite(overlay)
    labelled = Image.new("RGBA", (image.width, image.height + header_height))
    labelled.paste(header, (0, 0))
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
) -> None:
    """Render a normal or transition-state vibrational mode as an animated GIF.

    Uses graphRC to generate the trajectory, renders each frame as SVG,
    converts to PNG via cairosvg, and stitches the frames into a GIF.
    Automatic mode uses graphRC's TS identification; manual mode loads only
    the trajectory and builds ordinary topology with xyzgraph.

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
    is_normal_mode = gif_vib is not None
    mode = gif_vib if gif_vib is not None else 0
    if detect_nci:
        from xyzrender.nci_filter import resolve_nci_types

        resolve_nci_types(detect_nci)

    vib_kwargs = {}
    if vib_frames is not None:
        vib_kwargs["n_frames"] = vib_frames
    if auto_detect_ts is None:
        auto_detect_ts = not config.ts_bonds

    if not auto_detect_ts:
        try:
            from graphrc import load_trajectory
        except ImportError:
            msg = "Vibration GIF requires graphrc"
            raise ImportError(msg) from None

        trajectory = load_trajectory(path, mode=mode, save_to_disk=False, print_output=False, **vib_kwargs)
        frames = trajectory["frames"]
        frequencies = trajectory.get("frequencies")

        from xyzgraph import build_graph

        ts_data = frames[ts_frame]
        atoms = list(zip(ts_data["symbols"], [tuple(p) for p in ts_data["positions"]], strict=True))
        ts_graph = build_graph(atoms, charge=charge, multiplicity=multiplicity)
    else:
        try:
            from graphrc import run_vib_analysis
        except ImportError:
            msg = "Vibration GIF requires graphrc"
            raise ImportError(msg) from None

        results = run_vib_analysis(
            input_file=path,
            mode=mode,
            ts_frame=ts_frame,
            enable_graph=True,
            charge=charge,
            multiplicity=multiplicity,
            print_output=False,
            **vib_kwargs,
        )
        ts_graph = results["graph"]["ts_graph"]
        trajectory = results["trajectory"]
        frames = trajectory["frames"]
        frequencies = trajectory.get("frequencies")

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

    if not auto_detect_ts:
        _validate_manual_ts_bonds(ts_graph, config.ts_bonds)

    # NCI: detect once on TS geometry, apply to all frames
    fixed_ncis = None
    if detect_nci:
        from xyzgraph import detect_ncis

        from xyzrender.nci_filter import filter_ncis

        fixed_ncis = filter_ncis(detect_ncis(ts_graph), detect_nci)

    # Choose one orientation before the frame workers run. An explicit
    # reference takes precedence over PCA. Normal modes use the equilibrium
    # center for every transform so centering cannot alter displacements.
    orientation = None
    if reference_graph is not None:
        orientation = _compute_rotation(ts_graph, reference_graph)
    elif config.auto_orient:
        orientation = pca_matrix(np.array(frames[0]["positions"]))

    if orientation is not None:
        if is_normal_mode or reference_graph is None:
            frames = _orient_frames(frames, orientation, center=fixed_frame_center)
            _orient_graph(ts_graph, orientation, config.cell_data, center=fixed_frame_center)
        else:
            frames = _rotate_frames(frames, orientation)
        config = copy.copy(config)
        config.auto_orient = False

    rotation_center = np.asarray(frames[0]["positions"], dtype=float).mean(axis=0) if is_normal_mode else None

    if axis is None:
        if n_frames is not None:
            logger.warning("n_frames is ignored without axis")
        # Fixed viewport across all frames so every PNG has identical dimensions
        config = _fixed_viewport(frames, config, reference_frame=frames[0] if is_normal_mode else None)

        # graphRC's frames are already a full oscillation cycle — just loop
        logger.info("Rendering vibration GIF (%d frames)", len(frames))
        pngs = _render_frames(ts_graph, frames, config, fixed_ncis=fixed_ncis, frame_label=frame_label)
        _stitch_gif(pngs, output, fps, config=config)
        logger.info("Wrote %s", output)
        return

    n_vib = len(frames)
    rotations = max(1, round(n_frames / n_vib)) if n_frames is not None else 3
    total = n_vib * rotations
    if n_frames is not None and total != n_frames:
        logger.info("Rounded --rot-frames %d -> %d (%d vib x %d rotations)", n_frames, total, n_vib, rotations)

    # Cycle vibration frames for the full rotation
    all_frames = [frames[i % n_vib] for i in range(total)]

    axis_vec, axis_sign = _rotation_axis(axis)

    # Fixed viewport across all frames so every PNG has identical dimensions
    rot_cfg = _fixed_viewport(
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
        rot_cfg,
        fixed_ncis=fixed_ncis,
        rotation_axis=axis_vec,
        rotation_center=rotation_center,
        rotation_sign=axis_sign,
        bounce_degrees=bounce_degrees,
        frame_label=frame_label,
    )
    _stitch_gif(pngs, output, fps, config=config)
    logger.info("Wrote %s", output)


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
    """
    nodes = list(graph.nodes())

    # PCA: apply once to initial positions so GIF matches static SVG orientation
    if config.auto_orient:
        _pca_pos = np.array([graph.nodes[n]["position"] for n in nodes])
        _pca_centroid = _pca_pos.mean(axis=0)
        _pca_vt = pca_matrix(_pca_pos)
        _orient_graph(graph, _pca_vt, config.cell_data)
        if config.vectors:
            import copy as _cp

            config = _cp.copy(config)
            _o = np.array([va.origin for va in config.vectors])
            _d = np.array([va.vector for va in config.vectors])
            new_vecs = []
            for va, o, d in zip(
                config.vectors,
                (_pca_vt @ (_o - _pca_centroid).T).T,
                (_pca_vt @ _d.T).T,
                strict=True,
            ):
                nv = _cp.copy(va)
                nv.origin = o
                nv.vector = d
                new_vecs.append(nv)
            config.vectors = new_vecs
        # MO surfaces use a -30° x-axis tilt (same as Molecule.orient(tilt_degrees=-30.0))
        # so the GIF starting frame matches the static render orientation.
        if mo_params is not None:
            theta = np.radians(-30.0)
            c, s = np.cos(theta), np.sin(theta)
            rx = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
            _pos = np.array([graph.nodes[n]["position"] for n in nodes])
            _tilted = _pos @ rx.T  # centroid ≈ 0 after _orient_graph, so no translation needed
            for i, nid in enumerate(nodes):
                graph.nodes[nid]["position"] = tuple(_tilted[i].tolist())

    # Set up the cell origin (0,0,0) so it rotates it around
    # the molecular centre of mass, not around the origin.
    # _orient_graph already does this for the PCA path; this covers --no-orient.
    if "lattice" in graph.graph and "lattice_origin" not in graph.graph:
        graph.graph["lattice_origin"] = np.zeros(3)

    original_pos_array = np.array([graph.nodes[n]["position"] for n in nodes], dtype=float)
    original_lattice = np.array(graph.graph["lattice"], dtype=float) if "lattice" in graph.graph else None
    original_lattice_origin = (
        np.array(graph.graph["lattice_origin"], dtype=float) if "lattice_origin" in graph.graph else None
    )

    # Pass lattice to _rotation_axis for crystallographic hkl axis strings
    _lattice = config.cell_data.lattice if config.cell_data is not None else None
    axis_vec, axis_sign = _rotation_axis(axis, lattice=_lattice)
    frame = {"positions": original_pos_array.tolist(), "symbols": [graph.nodes[n]["symbol"] for n in nodes]}
    rot_cfg = _fixed_viewport([frame], config, rotation_axis=axis_vec)

    # Save original crystal state so we can recompute the rotated box each frame.
    _orig_lattice: np.ndarray | None = None
    _orig_cell_origin: np.ndarray | None = None
    _atom_centroid: np.ndarray | None = None
    if rot_cfg.cell_data is not None:
        _orig_lattice = rot_cfg.cell_data.lattice.copy()
        _orig_cell_origin = rot_cfg.cell_data.cell_origin.copy()
        _atom_centroid = original_pos_array.mean(axis=0)

    # Expand viewport if density surface extends beyond atoms
    if dens_params is not None and dens_cube is not None:
        from xyzrender.contours import compute_grid_positions

        pos_flat = compute_grid_positions(dens_cube)
        mask = dens_cube.grid_data >= dens_params.isovalue
        flat_indices = np.flatnonzero(mask)
        dens_pos = pos_flat[flat_indices]
        orig_atoms = np.array([p for _, p in dens_cube.atoms], dtype=float)
        atom_cent = orig_atoms.mean(axis=0)
        dens_r = float(np.linalg.norm(dens_pos - atom_cent, axis=1).max())
        needed = dens_r * 1.05  # 5% padding for blur/smoothing
        assert rot_cfg.fixed_span is not None  # set by _fixed_viewport
        current_half = rot_cfg.fixed_span / 2
        if needed > current_half:
            rot_cfg.fixed_span = 2 * needed
            logger.debug("Expanded GIF viewport for density: r=%.2f -> span=%.2f", dens_r, rot_cfg.fixed_span)

    if bounce_degrees is not None:
        phase = (np.arange(n_frames, dtype=float) / float(n_frames)) * 2.0 * np.pi
        angles = axis_sign * bounce_degrees * np.sin(phase)
        logger.info(
            "Rendering bounce GIF (%d frames, axis=%s, amplitude=%.2f°)",
            n_frames,
            axis,
            bounce_degrees,
        )
    else:
        step = 360.0 / n_frames
        angles = axis_sign * step * np.arange(n_frames, dtype=float)
        logger.info("Rendering rotation GIF (%d frames, axis=%s)", n_frames, axis)
    # Save pre-rotation vector data so each frame applies a fresh rotation (no drift).
    _gif_vec_origins = np.array([va.origin for va in rot_cfg.vectors]) if rot_cfg.vectors else np.full((0, 3), np.nan)
    _gif_vec_dirs = np.array([va.vector for va in rot_cfg.vectors]) if rot_cfg.vectors else np.full((0, 3), np.nan)
    _gif_vec_centroid = original_pos_array.mean(axis=0) if rot_cfg.vectors else np.full(3, np.nan)

    # Pre-populate surface caches with cube-invariant data (lobes, grid positions,
    # bounding radius) so workers only do the per-frame Kabsch rotation.
    import copy as _copy

    _mo_cache: dict = {}
    _dens_cache: dict = {}
    if mo_params is not None and mo_cube is not None:
        from xyzrender.mo import recompute_mo

        recompute_mo(graph, _copy.copy(rot_cfg), mo_params, mo_cube, rot_cfg.surface_opacity, _mo_cache)
    if dens_params is not None and dens_cube is not None:
        from xyzrender.dens import recompute_dens

        recompute_dens(graph, _copy.copy(rot_cfg), dens_params, dens_cube, rot_cfg.surface_opacity, _dens_cache)

    ctx = RotationFrameContext(
        axis_vec=axis_vec,
        angles=angles,
        rot_cfg=rot_cfg,
        vec_origins=_gif_vec_origins,
        vec_dirs=_gif_vec_dirs,
        vec_centroid=_gif_vec_centroid,
        orig_lattice=_orig_lattice,
        orig_cell_origin=_orig_cell_origin,
        atom_centroid=_atom_centroid,
        mo_params=mo_params,
        mo_cube=mo_cube,
        dens_params=dens_params,
        dens_cube=dens_cube,
        mo_cache=_mo_cache,
        dens_cache=_dens_cache,
    )
    worker = partial(
        _render_rot_frame,
        graph=graph,
        config=config,
        nodes=nodes,
        original_pos_array=original_pos_array,
        original_lattice=original_lattice,
        original_lattice_origin=original_lattice_origin,
        ctx=ctx,
    )
    pngs = _parallel_render(worker, range(n_frames), n_frames)

    for i, n in enumerate(nodes):
        graph.nodes[n]["position"] = tuple(original_pos_array[i].tolist())

    _stitch_gif(pngs, output, fps, config=config)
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
    if detect_nci:
        from xyzrender.nci_filter import resolve_nci_types

        resolve_nci_types(detect_nci)

    from xyzgraph import build_graph

    if not 0 <= reference_frame < len(frames):
        msg = f"Trajectory reference frame {reference_frame} is out of range for {len(frames)} frames"
        raise ValueError(msg)
    annotations = annotation_graph if annotation_graph is not None else reference_graph
    frame_atom_counts = {len(f["symbols"]) for f in frames}
    if len(frame_atom_counts) > 1 and not trj_bonds:
        # A shared graph assumes a fixed atom count; force the per-frame path.
        trj_bonds = True

    if trj_bonds:
        # Build one graph per frame so changing connectivity is shown correctly.
        for i, frame in enumerate(frames):
            atoms = list(zip(frame["symbols"], [tuple(p) for p in frame["positions"]], strict=True))
            g = build_graph(atoms, charge=charge, multiplicity=multiplicity, kekule=kekule)
            if annotations is not None:
                _copy_ts_nci_attrs(g, annotations)
            frame["graph"] = g
            logger.debug("Per-frame graph %d/%d: %d bonds", i + 1, len(frames), g.number_of_edges())
        bond_counts = [f["graph"].number_of_edges() for f in frames]
        logger.info(
            "Per-frame bonds: rebuilt %d graphs (bonds: %d..%d, last=%d)",
            len(frames),
            min(bond_counts),
            max(bond_counts),
            bond_counts[-1],
        )
        # Bond perception uses the last frame, independently of orientation.
        graph = frames[-1]["graph"]
    else:
        # Build graph from last frame (optimized geometry → correct bond orders)
        last = frames[-1]
        last_atoms = list(zip(last["symbols"], [tuple(p) for p in last["positions"]], strict=True))
        graph = build_graph(last_atoms, charge=charge, multiplicity=multiplicity, kekule=kekule)

        if annotations is not None:
            _copy_ts_nci_attrs(graph, annotations)

    # NCI: build analyzer once from the fixed topology, or rebuild per frame
    # when bonds change (trj_bonds) since π-systems / sites / pair list depend
    # on the graph.
    nci_analyzer = None
    if detect_nci and not trj_bonds:
        from xyzgraph.nci import NCIAnalyzer

        nci_analyzer = NCIAnalyzer(graph)

    # Apply viewer rotation if reference orientation was given
    if reference_graph is not None:
        logger.debug("Applying Kabsch rotation from viewer orientation")
        source = frames[reference_frame]
        real_nodes = [d for _, d in reference_graph.nodes(data=True) if d["symbol"] != "*"]
        if len(real_nodes) != len(source["symbols"]):
            msg = (
                "Trajectory reference orientation requires the reference graph and source frame "
                "to have the same atom count"
            )
            raise ValueError(msg)
        if [d["symbol"] for d in real_nodes] != source["symbols"]:
            raise ValueError("Trajectory reference graph and source frame must use the same atom order")
        target_positions = np.array([d["position"] for d in real_nodes])
        rot = kabsch_rotation(np.array(source["positions"]), target_positions)
        frames = _rotate_frames(frames, rot)
        config = copy.copy(config)
        config.auto_orient = False

    # PCA: compute once from first frame, apply consistently to all
    if config.auto_orient:
        vt = pca_matrix(np.array(frames[0]["positions"]))
        frames = _orient_frames(frames, vt)
        config = copy.copy(config)
        config.auto_orient = False

    axis_vec = None
    axis_sign = 1.0
    if axis:
        axis_vec, axis_sign = _rotation_axis(axis)

    # Fixed viewport across all frames so every PNG has identical dimensions
    config = _fixed_viewport(frames, config, rotation_axis=axis_vec)

    logger.info("Rendering trajectory GIF (%d frames%s)", len(frames), f", axis={axis}" if axis else "")
    pngs = _render_frames(
        graph,
        frames,
        config,
        nci_analyzer=nci_analyzer,
        detect_nci_per_frame=bool(detect_nci and trj_bonds),
        nci_types=detect_nci,
        rotation_axis=axis_vec,
        rotation_sign=axis_sign,
    )
    _stitch_gif(pngs, output, fps, config=config)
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
    animation (default 180°). Only used when *rotation_axis* is set.
    """
    import copy

    if config.auto_orient:
        vt = pca_matrix(np.array([graph.nodes[n]["position"] for n in graph.nodes()]))
        _orient_graph(graph, vt, config.cell_data)
        config = copy.copy(config)
        config.auto_orient = False

    from xyzrender.diffuse import diffuse_frames

    frames = diffuse_frames(
        graph,
        n_frames=n_frames,
        noise=noise,
        bonds=bonds,
        reverse=reverse,
        anchor=anchor,
    )

    axis_vec = None
    axis_sign = 1.0
    if rotation_axis:
        axis_vec, axis_sign = _rotation_axis(rotation_axis)

    config = _fixed_viewport(frames, config, rotation_axis=axis_vec)

    logger.info("Rendering diffuse GIF (%d frames%s)", len(frames), f", axis={rotation_axis}" if rotation_axis else "")
    pngs = _render_frames(
        graph, frames, config, rotation_axis=axis_vec, rotation_sign=axis_sign, rotation_degrees=rotation_degrees
    )
    _stitch_gif(pngs, output, fps, config=config)
    logger.info("Wrote %s", output)


def _fixed_viewport(
    frames: list[dict],
    config: RenderConfig,
    rotation_axis: np.ndarray | None = None,
    reference_frame: dict | None = None,
) -> RenderConfig:
    """Create a config with fixed viewport so every frame has identical canvas size.

    When *rotation_axis* is given, bound each atom's circular orbit in
    screen X and Y for any axis direction. A reference frame supplies the
    shared pivot; otherwise each frame uses its own atom centroid, matching
    the frame worker. Without rotation, use the tighter XY bounding box.

    """
    import copy

    from xyzgraph import DATA

    all_symbols = {s for f in frames for s in f["symbols"]}
    max_vdw = max(DATA.vdw.get(s, 1.5) for s in all_symbols)
    if config.vdw_indices is not None:
        atom_pad = max_vdw * config.vdw_scale
    else:
        atom_pad = max_vdw * config.atom_scale * 0.075

    all_pos = np.vstack([np.array(f["positions"]) for f in frames])
    reference_pos = all_pos if reference_frame is None else np.asarray(reference_frame["positions"], dtype=float)

    if rotation_axis is not None:
        centroid = reference_pos.mean(axis=0)
        axis = np.asarray(rotation_axis, dtype=float)
        axis = axis / np.linalg.norm(axis)
        if reference_frame is None:
            pivots = np.vstack(
                [np.broadcast_to(np.mean(f["positions"], axis=0), (len(f["positions"]), 3)) for f in frames]
            )
        else:
            pivots = np.broadcast_to(centroid, all_pos.shape)
        rel = all_pos - pivots
        along = rel @ axis
        perpendicular = np.linalg.norm(rel - np.outer(along, axis), axis=1)
        orbit_centers = pivots[:, :2] - centroid[:2] + np.outer(along, axis[:2])
        # Projection of a circle perpendicular to the axis onto each screen
        # coordinate has radius r * sqrt(1 - axis_component**2).
        orbit_radii = np.outer(perpendicular, np.sqrt(np.maximum(0.0, 1.0 - axis[:2] ** 2)))
        half_span = float((np.abs(orbit_centers) + orbit_radii).max()) + atom_pad
        fixed_span = 2 * max(half_span, 1e-6)
        center_xy = (float(centroid[0]), float(centroid[1]))
    else:
        xy = all_pos[:, :2]
        reference_xy = reference_pos[:, :2]
        reference_lo = reference_xy.min(axis=0)
        reference_hi = reference_xy.max(axis=0)
        center_xy = (
            float((reference_lo[0] + reference_hi[0]) / 2),
            float((reference_lo[1] + reference_hi[1]) / 2),
        )
        fixed_span = float(max(2 * (np.abs(xy - np.asarray(center_xy)).max() + atom_pad), 1e-6))

    cfg = copy.copy(config)
    cfg.fixed_span = fixed_span
    cfg.fixed_center = center_xy
    cfg.auto_orient = False
    # Deep-copy cell_data so GIF frame updates to lattice/cell_origin don't
    # mutate the caller's config object.
    if cfg.cell_data is not None:
        cfg.cell_data = copy.deepcopy(cfg.cell_data)
    logger.debug("Fixed viewport: span=%.2f, center=(%.2f, %.2f)", fixed_span, *center_xy)
    return cfg


def _axis_angle_matrix(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rodrigues rotation matrix for *axis* (unit vector) and *angle_deg* (degrees)."""
    theta = np.radians(angle_deg)
    k = axis / np.linalg.norm(axis)
    c, s = np.cos(theta), np.sin(theta)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return c * np.eye(3) + s * kx + (1 - c) * np.outer(k, k)


def _rotate_vectors_in_cfg(
    cfg: "RenderConfig",
    rot: np.ndarray,
    centroid: np.ndarray,
    src_origins: np.ndarray,
    src_dirs: np.ndarray,
) -> "RenderConfig":
    """Return a shallow copy of *cfg* with vector arrows rotated by *rot* around *centroid*.

    Uses *src_origins* / *src_dirs* as the reference un-rotated coordinates so
    the function can be called from a loop without accumulating floating-point
    error across frames.
    """
    import copy

    new_cfg = copy.copy(cfg)
    new_origins = centroid + (rot @ (src_origins - centroid).T).T
    new_dirs = (rot @ src_dirs.T).T
    new_vecs = []
    for va, o, d in zip(cfg.vectors, new_origins, new_dirs, strict=True):
        nv = copy.copy(va)
        nv.origin = o
        nv.vector = d
        new_vecs.append(nv)
    new_cfg.vectors = new_vecs
    return new_cfg


def _compute_rotation(original_graph: nx.Graph, rotated_graph: nx.Graph) -> np.ndarray:
    """Compute 3x3 rotation matrix from original to rotated graph positions."""
    n = original_graph.number_of_nodes()
    if rotated_graph.number_of_nodes() != n:
        msg = (
            "Trajectory reference orientation requires the reference graph and source frame to have the same atom count"
        )
        raise ValueError(msg)
    original_symbols = [original_graph.nodes[i].get("symbol") for i in range(n)]
    rotated_symbols = [rotated_graph.nodes[i].get("symbol") for i in range(n)]
    if all(symbol is not None for symbol in original_symbols + rotated_symbols) and original_symbols != rotated_symbols:
        raise ValueError("Trajectory reference graph and source frame must use the same atom order")
    orig = np.array([original_graph.nodes[i]["position"] for i in range(n)])
    rot = np.array([rotated_graph.nodes[i]["position"] for i in range(n)])
    return kabsch_rotation(orig, rot)


def _rotate_frames(frames: list[dict], rot: np.ndarray) -> list[dict]:
    """Apply rotation matrix to all frame positions."""
    rotated = []
    for frame in frames:
        pos = np.array(frame["positions"])
        centroid = pos.mean(axis=0)
        pos_rotated = (rot @ (pos - centroid).T).T + centroid
        new_frame = {
            "symbols": frame["symbols"],
            "positions": pos_rotated,
        }
        if "graph" in frame:
            new_frame["graph"] = frame["graph"]
        if "bond_opacities" in frame:
            new_frame["bond_opacities"] = frame["bond_opacities"]
        if "hull_opacity_factor" in frame:
            new_frame["hull_opacity_factor"] = frame["hull_opacity_factor"]
        rotated.append(new_frame)
    return rotated


@dataclass
class RotationFrameContext:
    """Bundled parameters for rotation GIF frame rendering."""

    axis_vec: np.ndarray
    angles: np.ndarray
    rot_cfg: "RenderConfig"
    vec_origins: np.ndarray
    vec_dirs: np.ndarray
    vec_centroid: np.ndarray
    orig_lattice: np.ndarray | None
    orig_cell_origin: np.ndarray | None
    atom_centroid: np.ndarray | None
    mo_params: "MOParams | None"
    mo_cube: "CubeData | None"
    dens_params: "DensParams | None"
    dens_cube: "CubeData | None"
    mo_cache: dict
    dens_cache: dict


def _render_rot_frame(
    frame_idx: int,
    graph: "nx.Graph",
    config: "RenderConfig",
    nodes: list,
    original_pos_array: np.ndarray,
    original_lattice: np.ndarray | None,
    original_lattice_origin: np.ndarray | None,
    ctx: RotationFrameContext,
) -> tuple[int, bytes]:
    """Worker: render one rotation GIF frame to PNG. Surfaces recomputed via Kabsch per frame."""
    import copy

    if original_lattice is not None:
        graph.graph["lattice"] = original_lattice.copy()
    if original_lattice_origin is not None:
        graph.graph["lattice_origin"] = original_lattice_origin.copy()

    total_angle = float(ctx.angles[frame_idx])
    rot_mat = _axis_angle_matrix(ctx.axis_vec, total_angle)

    centroid = original_pos_array.mean(axis=0)
    rotated = (rot_mat @ (original_pos_array - centroid).T).T + centroid
    for i, n in enumerate(nodes):
        graph.nodes[n]["position"] = tuple(rotated[i].tolist())

    frame_cfg = copy.copy(ctx.rot_cfg)

    if ctx.rot_cfg.vectors:
        frame_cfg = _rotate_vectors_in_cfg(ctx.rot_cfg, rot_mat, ctx.vec_centroid, ctx.vec_origins, ctx.vec_dirs)

    if ctx.rot_cfg.cell_data is not None and ctx.orig_lattice is not None:
        assert ctx.orig_cell_origin is not None
        assert ctx.atom_centroid is not None
        frame_cfg.cell_data = copy.deepcopy(ctx.rot_cfg.cell_data)
        frame_cfg.cell_data.lattice = ctx.orig_lattice @ rot_mat.T
        frame_cfg.cell_data.cell_origin = rot_mat @ (ctx.orig_cell_origin - ctx.atom_centroid) + ctx.atom_centroid

    # Rotate pore centroids with the molecule.
    if frame_cfg.pore_centroids:
        _pc = np.array(frame_cfg.pore_centroids)
        _pc_rot = (rot_mat @ (_pc - centroid).T).T + centroid
        frame_cfg.pore_centroids = [(float(c[0]), float(c[1]), float(c[2])) for c in _pc_rot]

    if ctx.mo_params is not None and ctx.mo_cube is not None:
        from xyzrender.mo import recompute_mo

        recompute_mo(graph, frame_cfg, ctx.mo_params, ctx.mo_cube, frame_cfg.surface_opacity, ctx.mo_cache)

    if ctx.dens_params is not None and ctx.dens_cube is not None:
        from xyzrender.dens import recompute_dens

        recompute_dens(graph, frame_cfg, ctx.dens_params, ctx.dens_cube, frame_cfg.surface_opacity, ctx.dens_cache)

    svg = render_svg(graph, frame_cfg, _log=False, _unique_ids=False)
    # Fit viewBox aspect so wide SVGs (e.g. molecule + colorbar) are not cropped.
    return frame_idx, svg_to_png_bytes(svg, size=config.canvas_size, fit_viewbox=True)


def _parallel_render(worker, items, total: int) -> list[bytes]:
    """Run *worker* over *items* in parallel; return ordered PNG list.

    Workers must return ``(idx, png_bytes)`` so results can be placed in order.
    Callers are responsible for including the ordering index in each item.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from pathlib import Path

    pngs = [b""] * total
    main_path = getattr(sys.modules["__main__"], "__file__", None)
    if multiprocessing.get_start_method() in ("spawn", "forkserver") and main_path and not Path(main_path).is_file():
        # Spawn cannot import <stdin>; copy inputs to retain process isolation.
        for i, item in enumerate(items, 1):
            frame_worker, frame_item = copy.deepcopy((worker, item))
            idx, png_data = frame_worker(frame_item)
            pngs[idx] = png_data
            _progress(i, total)
        return pngs

    pool = ProcessPoolExecutor(max_workers=min(total, multiprocessing.cpu_count()) or 1)
    try:
        futures = [pool.submit(worker, item) for item in items]
        for i, future in enumerate(as_completed(futures), 1):
            idx, png_data = future.result()
            pngs[idx] = png_data
            _progress(i, total)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return pngs


def _render_traj_frame(
    idx_frame: tuple[int, dict],
    graph: "nx.Graph",
    config: "RenderConfig",
    nci_analyzer: "NCIAnalyzer | None",
    fixed_ncis: list | None,
    detect_nci_per_frame: bool,
    nci_types: bool | str | list[str] | None,
    rotation_axis: np.ndarray | None,
    rotation_sign: float,
    angles: np.ndarray | None,
    rf_vec_origins: np.ndarray,
    rf_vec_dirs: np.ndarray,
    frame_label: str | None,
    rotation_center: np.ndarray | None = None,
) -> tuple[int, bytes]:
    """Worker: render one trajectory/vibration frame to PNG."""
    if nci_analyzer is not None or fixed_ncis is not None or detect_nci_per_frame:
        from xyzgraph.nci import build_nci_graph
    if rotation_axis is not None:
        from xyzrender.utils import apply_axis_angle_rotation

    idx, frame = idx_frame
    # Use per-frame graph when available (trj_bonds mode), otherwise shared graph.
    graph = frame.get("graph", graph)
    positions = frame["positions"]
    for i, (x, y, z) in enumerate(positions):
        graph.nodes[i]["position"] = (float(x), float(y), float(z))

    # Apply per-frame bond opacities (from diffuse GIF: fades stretched bonds)
    bond_opacities = frame.get("bond_opacities")
    if bond_opacities:
        for (i, j), op in bond_opacities.items():
            if graph.has_edge(i, j):
                graph[i][j]["diffuse_opacity"] = op

    if detect_nci_per_frame:
        from xyzgraph.nci import NCIAnalyzer

        ncis = NCIAnalyzer(graph).detect(np.array(positions))
        if nci_types is not None:
            from xyzrender.nci_filter import filter_ncis

            ncis = filter_ncis(ncis, nci_types)
        render_graph = build_nci_graph(graph, ncis)
    elif nci_analyzer is not None:
        ncis = nci_analyzer.detect(np.array(positions))
        if nci_types is not None:
            from xyzrender.nci_filter import filter_ncis

            ncis = filter_ncis(ncis, nci_types)
        render_graph = build_nci_graph(graph, ncis)
    elif fixed_ncis is not None:
        render_graph = build_nci_graph(graph, fixed_ncis)
    else:
        render_graph = graph

    frame_config = config
    hull_factor = frame.get("hull_opacity_factor")
    if hull_factor is not None and config.show_convex_hull:
        frame_config = copy.copy(config)
        frame_config.hull_opacity = config.hull_opacity * hull_factor
    if rotation_axis is not None and angles is not None:
        # Added NCI centroid nodes must not change the physical rotation pivot.
        _rg_centroid = np.asarray(positions, dtype=float).mean(axis=0) if rotation_center is None else rotation_center
        angle_deg = rotation_sign * float(angles[idx])
        rot_mat = _axis_angle_matrix(rotation_axis, angle_deg)
        apply_axis_angle_rotation(render_graph, rotation_axis, angle_deg, center=_rg_centroid)
        if config.vectors:
            frame_config = _rotate_vectors_in_cfg(config, rot_mat, _rg_centroid, rf_vec_origins, rf_vec_dirs)

    svg = render_svg(render_graph, frame_config, _log=False)
    # Fit viewBox aspect so wide SVGs (e.g. molecule + colorbar) are not cropped.
    png = svg_to_png_bytes(svg, size=config.canvas_size, fit_viewbox=True)
    if frame_label is not None:
        png = _add_png_label(png, frame_label, frame_config)
    return idx, png


def _render_frames(
    graph: nx.Graph,
    frames: list[dict],
    config: RenderConfig,
    *,
    nci_analyzer: NCIAnalyzer | None = None,
    fixed_ncis: list | None = None,
    detect_nci_per_frame: bool = False,
    nci_types: bool | str | list[str] | None = None,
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
    *nci_types* optionally filters the per-frame detections before graph
    decoration.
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
    _rf_vec_origins = (
        np.array([va.origin for va in config.vectors])
        if (config.vectors and rotation_axis is not None)
        else np.full((0, 3), np.nan)
    )
    _rf_vec_dirs = (
        np.array([va.vector for va in config.vectors])
        if (config.vectors and rotation_axis is not None)
        else np.full((0, 3), np.nan)
    )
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
        rotation_sign=rotation_sign,
        angles=angles,
        rf_vec_origins=_rf_vec_origins,
        rf_vec_dirs=_rf_vec_dirs,
        frame_label=frame_label,
    )
    return _parallel_render(worker, enumerate(frames), total)


def _stitch_gif(pngs: list[bytes], output: str, fps: int, *, config: RenderConfig | None = None) -> None:
    """Stitch PNG frames into an animated GIF."""
    try:
        from PIL import Image
    except ImportError:
        msg = "GIF generation requires Pillow"
        raise ImportError(msg) from None

    banded = config is not None and (
        config.gradient == "bands" or any(region.config.gradient == "bands" for region in config.style_regions)
    )
    images = []
    for png_data in pngs:
        img = Image.open(BytesIO(png_data)).convert("RGBA")
        # Preserve close band colours only where requested. Other frames keep
        # their existing encoder, including those containing transparency.
        if banded and img.getchannel("A").getextrema() == (255, 255):
            img = img.convert("RGB").quantize()
        images.append(img)

    duration = int(1000 / fps)
    logger.debug("Stitching %d frames at %d fps (%d ms/frame)", len(images), fps, duration)
    images[0].save(output, save_all=True, append_images=images[1:], duration=duration, loop=0, disposal=2)
