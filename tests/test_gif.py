"""Tests for gif.py — rotation axis parsing and GIF rendering."""

import builtins
import concurrent.futures as cf
import copy
import json
import multiprocessing
import os
import pickle
import re
import subprocess
import sys
import tempfile
from dataclasses import replace
from functools import partial
from io import BytesIO
from itertools import product
from pathlib import Path
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import graphrc
import networkx as nx
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageSequence
from xyzgraph import DATA
from xyzgraph.nci import NCIData

from tests.conftest import STRUCTURES, make_cube, make_graph
from xyzrender import Molecule, api, build_config, gif, load, readers, render, render_gif
from xyzrender.api import GIFResult
from xyzrender.appearance import bind_appearance
from xyzrender.cmap import bond_color_hex
from xyzrender.colors import resolve_color
from xyzrender.config import build_render_config
from xyzrender.cube import parse_cube
from xyzrender.cube_surfaces import prime_cube_surface
from xyzrender.diffuse import diffuse_frames
from xyzrender.gif import (
    _add_png_label,
    _axis_angle_matrix,
    _format_vibrational_frequency,
    _frame_center,
    _frame_config,
    _limit_normal_mode_scale,
    _normal_mode_normalization_scale,
    _render_label_header,
    _render_rot_frame,
    _render_traj_frame,
    _rotation_axis,
    _scale_vibration_frames,
    _stitch_gif,
    _transform_frames,
    render_trajectory_gif,
)
from xyzrender.nci_filter import NCI_GROUPS, resolve_nci_types
from xyzrender.readers import load_trajectory_frames, load_vibration_source
from xyzrender.renderer import animation_viewport, drawing_scene, fit_scene, scene_bounds
from xyzrender.surfaces import bind_surface
from xyzrender.types import (
    ATOM_APPEARANCE,
    CellData,
    MOParams,
    NCIParams,
    OverlayConfig,
    RenderConfig,
    SceneState,
    SurfaceCache,
    VectorArrow,
)
from xyzrender.utils import RigidTransform


def _serial_jobs(_pool, worker, items, total):
    results = [None] * total
    for item in items:
        owned_worker, owned_item = copy.deepcopy((worker, item))
        idx, value = owned_worker(owned_item)
        results[idx] = value
    return results


def _mode_source(tmp_path, frame, *, charge=0):
    """Give mocked generation a real input with matching ordered identities."""
    source = tmp_path / "mode.cjson"
    source.write_text(
        json.dumps(
            {
                "chemicalJson": 1,
                "atoms": {
                    "elements": {"number": [DATA.s2n[s] for s in frame["symbols"]]},
                    "coords": {"3d": np.asarray(frame["positions"]).ravel().tolist()},
                },
                "properties": {"totalCharge": charge},
            }
        )
    )
    return source


def _tiny_molecule() -> Molecule:
    return Molecule(graph=make_graph([("C", (0.0, 0.0, 0.0)), ("H", (1.0, 0.0, 0.0))], [(0, 1)]))


def _capture_rotation_cfg():
    """Patch _render_rotation_gif and return (context-manager, captured-dict)."""
    captured: dict = {}

    def _spy(scene, output=None, **_):
        captured["scene"] = scene
        captured["cfg"] = scene.config

    return patch("xyzrender.gif._render_rotation_gif", side_effect=_spy), captured


@pytest.fixture
def capture_traj_frames(monkeypatch):
    """Patch _render_frames and _stitch_gif, returning the dict populated on each call."""
    captured: dict = {}

    def _spy(graph, frames, config, _state, **_):
        captured["graph"] = graph
        captured["frames"] = frames
        captured["config"] = config
        return [b""] * len(frames)

    monkeypatch.setattr(gif, "_render_frames", _spy)
    monkeypatch.setattr(gif, "_stitch_gif", lambda *args, **kwargs: None)
    return captured


@pytest.fixture
def capture_painted_svgs(monkeypatch):
    """Record every SVG returned by gif._paint_svg using the serial job runner."""
    svgs: list[str] = []
    original = gif._paint_svg

    def _record(*args, **kwargs):
        svg = original(*args, **kwargs)
        svgs.append(svg)
        return svg

    monkeypatch.setattr(gif, "_paint_svg", _record)
    monkeypatch.setattr(gif, "_collect_jobs", _serial_jobs)
    return svgs


def test_trajectory_gif_from_stdin(tmp_path):
    output = tmp_path / "stdin.gif"
    source = (
        "import multiprocessing\n"
        "multiprocessing.set_start_method('spawn')\n"
        "from xyzrender import render_gif\n"
        f"render_gif({str(STRUCTURES / 'sn2.v000.xyz')!r}, gif_trj=True, orient=False, "
        f"canvas_size=100, output={str(output)!r})\n"
    )
    subprocess.run([sys.executable, "-"], input=source, text=True, check=True, capture_output=True, timeout=30)
    with Image.open(output) as image:
        image.seek(1)


def test_gif_worker_exit_propagates(tmp_path):
    source = (
        "import multiprocessing, os\n"
        "from xyzrender.gif import _parallel_render\n"
        "def die(item, *, spool_dir):\n"
        "    os._exit(item)\n"
        "if __name__ == '__main__':\n"
        "    multiprocessing.set_start_method('spawn')\n"
        "    _parallel_render(die, [1], 1, center=(0, 0))\n"
    )
    script = tmp_path / "worker_exit.py"
    script.write_text(source)
    result = subprocess.run(
        [sys.executable, str(script)],
        env={**os.environ, "TMPDIR": str(tmp_path), "PYTHONPATH": str(Path(gif.__file__).resolve().parents[1])},
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode != 0
    assert "BrokenProcessPool" in result.stderr
    assert not list(tmp_path.glob("xyzrender-frames-*"))


def test_trajectory_orientation_uses_matching_frame(tmp_path, capture_traj_frames):
    path = tmp_path / "methane.xyz"
    frame = "5\nmethane\nC 2 0 0\nH 2.63 .63 .63\nH 2.63 -.63 -.63\nH 1.37 .63 -.63\nH 1.37 -.63 .63\n"
    path.write_text(frame * 2)
    original = load_trajectory_frames(path)

    cfg = RenderConfig(auto_orient=True, hide_h=True)
    render_gif(path, gif_trj=True, orient=False, config=cfg, output=tmp_path / "raw.gif")
    for before, after in zip(original, capture_traj_frames["frames"], strict=True):
        np.testing.assert_array_equal(after["positions"], before["positions"])
    assert cfg.auto_orient is True

    reference = load(path).graph
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for node in reference.nodes.values():
        node["position"] = tuple(np.array(node["position"]) @ rotation.T)
    edge = (0, 1)  # a real C-H bond in methane
    reference.edges[edge]["TS"] = True
    render_gif(path, gif_trj=True, config=cfg, reference_graph=reference, output=tmp_path / "rotated.gif")
    for before, after in zip(original, capture_traj_frames["frames"], strict=True):
        positions = np.array(before["positions"])
        center = positions.mean(axis=0)
        np.testing.assert_allclose(after["positions"], (positions - center) @ rotation.T + center, atol=1e-10)
    assert capture_traj_frames["graph"].edges[edge]["TS"] is True
    bind_appearance(capture_traj_frames["graph"], capture_traj_frames["config"])
    assert not capture_traj_frames["graph"].nodes[1][ATOM_APPEARANCE].hidden
    assert all(capture_traj_frames["graph"].nodes[node][ATOM_APPEARANCE].hidden for node in (2, 3, 4))

    mol = load(path, trajectory=True)
    mol._apply_camera(rotation)
    render_gif(mol, gif_trj=True, orient=False, output=tmp_path / "known.gif")
    for before, after in zip(original, capture_traj_frames["frames"], strict=True):
        positions = np.array(before["positions"])
        center = positions.mean(axis=0)
        np.testing.assert_allclose(after["positions"], (positions - center) @ rotation.T + center, atol=1e-10)

    render_gif(path, gif_trj=True, orient=True, output=tmp_path / "automatic.gif")
    automatic = np.array([f["positions"] for f in capture_traj_frames["frames"]])
    before = np.array([data["position"] for _, data in mol.graph.nodes(data=True)])
    render_gif(mol, gif_trj=True, orient=True, output=tmp_path / "new-automatic.gif")
    np.testing.assert_allclose([f["positions"] for f in capture_traj_frames["frames"]], automatic, atol=1e-10)
    np.testing.assert_array_equal([data["position"] for _, data in mol.graph.nodes(data=True)], before)


# ---------------------------------------------------------------------------
# _rotation_axis — unit tests (no I/O)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "lattice", "expected_ax", "expected_sign"),
    [
        ("x", None, [1, 0, 0], 1.0),
        ("y", None, [0, 1, 0], 1.0),
        ("z", None, [0, 0, 1], 1.0),
        ("-y", None, [0, 1, 0], -1.0),
        (
            "-121",
            np.array([[0.0, 2.0, 0.0], [-3.0, 1.0, 0.0], [0.0, 0.0, 4.0]]),
            np.array([-3, 2, 2]) / np.sqrt(17),
            -1.0,
        ),
    ],
    ids=["x", "y", "z", "-y", "hkl"],
)
def test_rotation_axis(spec, lattice, expected_ax, expected_sign):
    ax, sign = _rotation_axis(spec, lattice=lattice)
    assert np.allclose(ax, expected_ax)
    assert sign == expected_sign


def test_rotation_axis_diagonal_and_missing_lattice():
    ax, _sign = _rotation_axis("xy", lattice=None)
    assert np.allclose(np.linalg.norm(ax), 1.0)
    assert ax[2] == pytest.approx(0.0)
    ax2, _ = _rotation_axis("yx", lattice=None)
    assert not np.allclose(ax, ax2)  # different diagonal
    with pytest.raises(ValueError, match="lattice"):
        _rotation_axis("110", lattice=None)


# ---------------------------------------------------------------------------
# Raw GIF entry points — real output and input ownership
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("motion", ["rotation", "diffuse"])
def test_raw_gif_owns_input_and_emits_requested_orientation(tmp_path, motion):
    graph = make_graph(
        [("C", (0.0, -2.0, 0.0), {"diagnostic_callback": lambda: None}), ("O", (0.0, 2.0, 0.0))],
        [(0, 1, {"bond_order": 1.0, "diagnostic_callback": lambda: None})],
        diagnostic_callback=lambda: None,
    )
    lattice, origin = np.eye(3) * 6, np.array([0.1, 0.2, 0.3])
    cfg = RenderConfig(auto_orient=True, canvas_size=128, show_cell=False)
    mol = Molecule(graph=graph, cell_data=CellData(lattice=lattice.copy(), cell_origin=origin.copy()))
    out = tmp_path / f"{motion}.gif"
    if motion == "rotation":
        render_gif(mol, config=cfg, orient=True, ghosts=False, gif_rot="y", rot_frames=4, gif_fps=5, output=out)
    else:
        render_gif(
            mol,
            config=cfg,
            orient=True,
            ghosts=False,
            gif_diffuse=True,
            diffuse_frames=4,
            gif_fps=5,
            diffuse_noise=0,
            diffuse_reverse=False,
            output=out,
        )
    # The input bond is vertical; the actual first rendered frame must be horizontal after PCA.
    with Image.open(out) as image:
        foreground = np.any(np.asarray(image.convert("RGB")) < 200, axis=2)
    y, x = np.where(foreground)
    assert np.ptp(x) > 2 * np.ptp(y)
    assert [graph.nodes[node]["position"] for node in graph] == [(0.0, -2.0, 0.0), (0.0, 2.0, 0.0)]
    assert "lattice" not in graph.graph
    assert mol.cell_data is not None
    np.testing.assert_array_equal(mol.cell_data.lattice, lattice)
    np.testing.assert_array_equal(mol.cell_data.cell_origin, origin)
    assert cfg.auto_orient is True


# ---------------------------------------------------------------------------
# trj_bonds — per-frame bond detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recenter", [False, True])
def test_transform_frames_preserves_extra_keys(recenter):
    """View policy preserves source identity, companions and known pose."""
    frame = {
        "symbols": ["C", "H"],
        "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        "graph": object(),
        "bond_opacities": {(0, 1): 0.5},
        "hull_opacity_factor": 0.8,
        "_source": object(),
        "_pose": RigidTransform(np.eye(3), np.zeros(3), np.array([0, 0, 2])),
    }
    out = _transform_frames([frame], np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), recenter=recenter)
    assert out[0]["graph"] is frame["graph"]
    assert out[0]["bond_opacities"] == {(0, 1): 0.5}
    assert out[0]["hull_opacity_factor"] == 0.8
    assert out[0]["_source"] is frame["_source"]
    np.testing.assert_allclose(
        out[0]["positions"], [[0 if recenter else 0.5, -0.5, 0], [0 if recenter else 0.5, 0.5, 0]]
    )
    np.testing.assert_allclose(out[0]["_pose"].points(np.array(frame["positions"]) - [0, 0, 2]), out[0]["positions"])


# ---------------------------------------------------------------------------
# Vibrational modes — amplitude, labels, and fixed camera reference
# ---------------------------------------------------------------------------


@pytest.fixture
def normal_mode_render(monkeypatch, tmp_path):
    """Capture normal-mode frames without rasterising or running TS analysis."""
    trajectory = {
        "frames": [
            {"symbols": ["C", "C"], "positions": [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]},
            {"symbols": ["C", "C"], "positions": [[0.1, 0.0, 0.0], [1.3, 0.0, 0.0]]},
        ],
        "frequencies": [100.0, 1234.567],
    }
    load_trajectory = Mock(return_value=trajectory)
    render_frames = Mock(return_value=[b"", b""])
    monkeypatch.setattr(graphrc, "load_trajectory", load_trajectory)
    monkeypatch.setattr(graphrc, "run_vib_analysis", Mock(side_effect=AssertionError("TS analysis must not run")))
    monkeypatch.setattr(gif, "_render_frames", render_frames)
    monkeypatch.setattr(gif, "_stitch_gif", Mock())
    return _mode_source(tmp_path, trajectory["frames"][0]), trajectory, load_trajectory, render_frames


def test_scale_vibration_frames_about_equilibrium():
    frames = [
        {"symbols": ["H"], "positions": [[1.0, 2.0, 3.0]]},
        {"symbols": ["H"], "positions": [[1.2, 1.5, 4.0]]},
    ]
    scaled = _scale_vibration_frames(frames, 2.0)

    assert scaled[0]["positions"] == [[1.0, 2.0, 3.0]]
    assert np.allclose(scaled[1]["positions"], [[1.4, 1.0, 5.0]])
    assert frames[1]["positions"] == [[1.2, 1.5, 4.0]]


def test_normal_mode_normalization_uses_active_atom_rms():
    frames = [
        {"positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]},
        {"positions": [[0.1, 0.0, 0.0], [1.2, 0.0, 0.0], [2.001, 0.0, 0.0]]},
    ]
    scaled = _scale_vibration_frames(frames, _normal_mode_normalization_scale(frames))
    displacement = np.asarray(scaled[1]["positions"]) - np.asarray(scaled[0]["positions"])
    active_rms = np.sqrt(np.mean(np.square(np.linalg.norm(displacement[:2], axis=1))))

    assert active_rms == pytest.approx(0.25)
    assert displacement[0, 0] / displacement[1, 0] == pytest.approx(0.5)


def test_normal_mode_normalization_handles_zero_displacement():
    frames = [{"positions": [[0.0, 0.0, 0.0]]}, {"positions": [[0.0, 0.0, 0.0]]}]
    assert _normal_mode_normalization_scale(frames) == 1.0


@pytest.mark.parametrize(
    ("displaced_position", "expected_scale"),
    [
        pytest.param([-1.0, 0.0, 0.0], 0.475, id="bond-compression"),
        pytest.param([0.0, 1.0, 0.0], 2.0, id="bond-rotation"),
        pytest.param([0.9, 0.0, 0.0], 2.0, id="safe-amplitude"),
    ],
)
def test_limit_normal_mode_scale(displaced_position, expected_scale):
    frames = [
        {"positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]},
        {"positions": [[0.0, 0.0, 0.0], displaced_position]},
    ]
    assert _limit_normal_mode_scale(frames, nx.Graph([(0, 1)]), requested_scale=2.0) == pytest.approx(expected_scale)


def test_format_vibrational_frequency_preserves_sign():
    assert _format_vibrational_frequency(1234.567) == "\u03bd\u0303 = 1234.6 cm⁻¹"
    assert _format_vibrational_frequency(-748.483) == "\u03bd\u0303 = -748.5 cm⁻¹"


def test_render_gif_normal_mode_selection_and_scale(tmp_path, normal_mode_render):
    source, _trajectory, mock_load, mock_render = normal_mode_render
    render_gif(source, gif_vib=1, vib_scale=2.0, orient=False, output=tmp_path / "mode.gif")

    assert mock_load.call_args.kwargs["mode"] == 1
    assert mock_load.call_args.kwargs["save_to_disk"] is False
    graph, rendered_frames, config, _state = mock_render.call_args.args
    assert np.allclose(rendered_frames[1]["positions"], [[0.5, 0.0, 0.0], [0.9, 0.0, 0.0]])
    assert not any(data.get("TS") for _i, _j, data in graph.edges(data=True))
    assert config.ts_bonds == []


def test_render_gif_normal_mode_frequency_label(tmp_path, normal_mode_render):
    source, _trajectory, _mock_load, mock_render = normal_mode_render
    config = RenderConfig(padding=10)
    render_gif(source, gif_vib=1, config=config, vib_label=True, orient=False, output=tmp_path / "mode.gif")

    assert mock_render.call_args.kwargs["frame_label"] == "\u03bd\u0303 = 1234.6 cm⁻¹"
    assert mock_render.call_args.args[2].padding == config.padding == 10


def test_render_gif_normal_mode_rejects_imaginary_frequency(tmp_path, normal_mode_render):
    source, trajectory, _mock_load, mock_render = normal_mode_render
    trajectory["frequencies"] = [-748.483]
    with pytest.raises(ValueError, match=r"gif_vib=0.*imaginary frequency.*gif_ts=True explicitly"):
        render_gif(source, gif_vib=0, orient=False, output=tmp_path / "imaginary.gif")
    mock_render.assert_not_called()


@pytest.mark.parametrize(
    ("config", "no_hy", "hidden"),
    [
        ("default", False, False),
        ("default", True, True),
        ({"hide_h": True}, False, True),
        (RenderConfig(hide_h=True), False, True),
    ],
)
def test_render_gif_normal_mode_hydrogen_visibility(tmp_path, normal_mode_render, config, no_hy, hidden):
    source, _trajectory, _mock_load, mock_render = normal_mode_render
    render_gif(source, gif_vib=0, config=config, no_hy=no_hy, output=tmp_path / "mode.gif")
    assert mock_render.call_args.args[2].hide_h is hidden


@pytest.mark.parametrize(
    ("ts_bonds", "auto_detect", "expected"),
    [(None, True, []), ([], False, []), ([(1, 3)], False, [(0, 2)])],
)
def test_render_gif_ts_detection_mode(tmp_path, ts_bonds, auto_detect, expected):
    frames = [{"symbols": ["C", "C", "C"], "positions": [[0, 0, 0], [1.4, 0, 0], [2.8, 0, 0]]}]
    auto_graph = make_graph([("C", p) for p in frames[0]["positions"]], [(0, 1, {"TS": True})])
    analysis = {"graph": {"ts_graph": auto_graph}, "trajectory": {"frames": frames, "frequencies": [-748.483]}}

    with (
        patch("graphrc.load_trajectory", return_value={"frames": frames}) as mock_load,
        patch("graphrc.run_vib_analysis", return_value=analysis) as mock_analysis,
        patch("xyzrender.gif._render_frames", return_value=[b""]) as mock_render,
        patch("xyzrender.gif._stitch_gif"),
    ):
        render_gif(
            _mode_source(tmp_path, frames[0]),
            gif_ts=True,
            ts_bonds=ts_bonds,
            vib_frames=4,
            orient=False,
            output=tmp_path / "ts.gif",
        )

    assert mock_analysis.call_count == int(auto_detect)
    assert mock_load.call_count == int(not auto_detect)
    if auto_detect:
        assert mock_analysis.call_args.kwargs["save_trajectory"] is False
        assert mock_analysis.call_args.kwargs["save_displacement"] is False
    else:
        assert mock_load.call_args.kwargs["save_to_disk"] is False
    graph, _frames, config, _state = mock_render.call_args.args
    assert any(data.get("TS") for _i, _j, data in graph.edges(data=True)) is auto_detect
    assert config.ts_bonds == expected


@pytest.mark.parametrize("gif_rot", [None, "z"])
def test_render_gif_normal_mode_keeps_shared_camera_center(tmp_path, normal_mode_render, gif_rot):
    """Camera centring must not turn a vibration into motion of stationary atoms."""
    source, trajectory, _mock_load, mock_render = normal_mode_render
    trajectory["frames"] = [
        {"symbols": ["C", "C"], "positions": [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]},
        {"symbols": ["C", "C"], "positions": [[0.0, 0.0, 0.0], [1.5, 0.2, 0.1]]},
    ]
    render_gif(source, gif_vib=0, gif_rot=gif_rot, orient=True, vib_frames=4, output=tmp_path / "vib.gif")

    _graph, rendered_frames, config, _state = mock_render.call_args.args
    initial = np.asarray(rendered_frames[0]["positions"])
    displaced = np.asarray(rendered_frames[1]["positions"])
    np.testing.assert_allclose(initial.mean(axis=0), np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(displaced[0], initial[0], atol=1e-12)
    assert np.linalg.norm(displaced[1] - initial[1]) == pytest.approx(0.25)
    np.testing.assert_allclose(mock_render.call_args.kwargs["center"], [0.0, 0.0], atol=1e-12)
    assert config.auto_orient is False


@pytest.mark.parametrize("axis", [None, np.array([0.0, 1.0, 0.0])])
def test_vibration_viewport_contains_asymmetric_displacements(axis):
    frames = [
        {"symbols": ["C", "C"], "positions": [[0, 0, 0], [0, 1, 0]]},
        {"symbols": ["C", "C"], "positions": [[0, 0, 0], [0, 3, 0]]},
    ]
    center = np.asarray(frames[0]["positions"]).mean(axis=0)
    bounds = []
    for frame in frames:
        graph = make_graph([("C", p) for p in frame["positions"]])
        cfg = RenderConfig()
        scene = drawing_scene(graph, cfg, bind_appearance(graph, cfg))
        bounds.append(scene_bounds(scene, rotation_axis=axis, rotation_center=center))
    span, fitted_center = animation_viewport(bounds, tuple(center[:2]))
    np.testing.assert_allclose(fitted_center, [0, 0.5])
    assert span > 5.0  # furthest atom is 2.5 Å from the fixed centre


@pytest.mark.parametrize("normal_mode", [False, True])
def test_vibration_dispatch_preserves_loaded_electronic_state(tmp_path, monkeypatch, normal_mode):
    frame = {"symbols": ["C"], "positions": [[0.0, 0.0, 0.0]]}
    source = _mode_source(tmp_path, frame, charge=1)
    generation = Mock(return_value={"frames": [frame], "frequencies": [100.0]})
    monkeypatch.setattr("graphrc.load_trajectory", generation)
    mol = load(source, vibration_mode=0, multiplicity=2)
    admitted = mol._vibration
    assert admitted is not None
    source.unlink()  # Rendering must consume admitted state, not reopen input.
    worker = Mock()
    monkeypatch.setattr("xyzrender.gif._render_vibration_gif", worker)
    render_gif(
        mol,
        gif_vib=0 if normal_mode else None,
        gif_ts=not normal_mode,
        ts_bonds=[],
        output=tmp_path / "charged.gif",
    )
    actual = worker.call_args.kwargs["mol"]
    assert actual._vibration is admitted
    assert actual.graph.graph["total_charge"] == 1
    assert actual.graph.graph["multiplicity"] == 2
    assert admitted.sources[0].charge == 1
    assert admitted.sources[0].multiplicity == 2
    generation.assert_called_once()
    assert mol.graph.graph["total_charge"] == 1
    assert mol.graph.graph["multiplicity"] == 2


def test_diffusion_keeps_atom_rows_and_anchors_independent_of_source_insertion_order(tmp_path):
    positions = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 3.0, 0.0)]
    generated = []
    for order in ((0, 1, 2), (2, 0, 1)):
        graph = nx.Graph()
        graph.add_nodes_from((node, {"symbol": "C", "position": positions[node]}) for node in order)
        graph.add_edge(0, 1, bond_order=1.0)
        with patch("xyzrender.gif._parallel_render", return_value=[b""]) as jobs, patch("xyzrender.gif._stitch_gif"):
            render_gif(
                Molecule(graph),
                gif_diffuse=True,
                diffuse_frames=2,
                diffuse_reverse=False,
                anchor="1",
                orient=False,
                output=tmp_path / "diffuse.gif",
            )
        generated.append([frame for _, frame, _ in jobs.call_args.args[1]])
        assert list(graph) == list(order)
    assert generated[0] == generated[1]
    assert all(frame["positions"][0] == list(positions[0]) for frame in generated[0])
    assert generated[0][-1]["bond_opacities"][(0, 1)] < 1


def test_vibration_admission_binds_generated_geometry_cell_and_nci(tmp_path):
    frames = [{"symbols": ["C", "C", "C"], "positions": [[0, 0, 0], [1.4, 0, 0], [2.8, 0, 0]]}]
    ts_graph = make_graph(
        [("C", np.array(p) + 10) for p in frames[0]["positions"]],
        lattice=np.diag([8.0, 9.0, 10.0]),
        lattice_origin=np.array([1.0, 2.0, 3.0]),
    )
    analysis = {"graph": {"ts_graph": ts_graph}, "trajectory": {"frames": frames}}
    detected = [
        NCIData("hbond", (0,), (1,), (), {}, 1.0),
        NCIData("pi_pi_parallel", (1,), (2,), (), {}, 1.0),
    ]

    def _detect(graph):
        np.testing.assert_allclose(
            np.asarray([data["position"] for _, data in graph.nodes(data=True)]),
            np.asarray(frames[0]["positions"], dtype=float),
        )
        graph.graph["ncis"] = detected
        return detected

    with (
        patch("graphrc.run_vib_analysis", return_value=analysis),
        patch("xyzgraph.detect_ncis", side_effect=_detect),
        patch("xyzrender.gif._render_frames", return_value=[b""]) as mock_render,
        patch("xyzrender.gif._stitch_gif"),
    ):
        mol = load(_mode_source(tmp_path, frames[0]), vibration_mode=0, ts_detect=True, nci_detect="hb")
        render_gif(mol, gif_ts=True, orient=False, output=tmp_path / "ts.gif")

    assert [nci.type for nci in mock_render.call_args.kwargs["fixed_ncis"]] == ["hbond"]
    graph, rendered_frames, config, state = mock_render.call_args.args
    _frame_cfg, frame_state = _frame_config(graph, rendered_frames[0], config, state)
    assert frame_state.cell_data is not None
    np.testing.assert_allclose(frame_state.cell_data.lattice, np.diag([8.0, 9.0, 10.0]))
    np.testing.assert_allclose(frame_state.cell_data.cell_origin, [1.0, 2.0, 3.0])


@pytest.mark.parametrize("ts_bonds", [[(1, 1)], [(1, 999)]])
def test_render_gif_ts_rejects_invalid_manual_bonds(tmp_path, ts_bonds):
    frames = [{"symbols": ["C", "C"], "positions": [[0, 0, 0], [1.4, 0, 0]]}]
    with (
        patch("graphrc.load_trajectory", return_value={"frames": frames}),
        patch("graphrc.run_vib_analysis", side_effect=AssertionError("automatic TS identification ran")),
        pytest.raises(ValueError, match="ts-bond"),
    ):
        render_gif(
            _mode_source(tmp_path, frames[0]),
            gif_ts=True,
            ts_bonds=ts_bonds,
            vib_frames=4,
            orient=False,
            output=tmp_path / "ts.gif",
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"gif_vib": -1}, "zero-based"),
        ({"gif_rot": "1234"}, "invalid gif_rot"),
        ({"gif_vib": 0, "vib_scale": 0}, "> 0"),
        ({"gif_vib": 0, "vib_scale": float("nan")}, "finite"),
        ({"gif_vib": 0, "vib_scale": float("inf")}, "finite"),
        ({"gif_vib": 0, "vib_frames": 0}, "multiple of 4"),
        ({"gif_vib": 0, "vib_frames": 3}, "multiple of 4"),
        ({"gif_vib": 0, "vib_frames": True}, "multiple of 4"),
        ({"gif_diffuse": True, "overlay": "unused.xyz"}, "overlay=.*gif_rot"),
        ({"gif_vib": 0, "only": []}, "only/exclude atom filters"),
        ({"gif_ts": True, "exclude": [1]}, "only/exclude atom filters"),
        ({"gif_trj": True, "only": ""}, "only/exclude atom filters"),
        ({"gif_bounce": 0.0}, "gif_bounce must be > 0"),
        ({"gif_bounce": -10.0}, "gif_bounce must be > 0"),
        ({"gif_bounce": (30.0, "x"), "gif_rot": "y"}, "gif_bounce and gif_rot are mutually exclusive"),
        ({"gif_bounce": (30.0, "qq")}, "invalid gif_bounce axis"),
    ],
)
def test_render_gif_rejects_invalid_options(tmp_path, monkeypatch, kwargs, match):
    unread = Mock(side_effect=AssertionError("source read before request validation"))
    monkeypatch.setattr("xyzrender.readers.read_source", unread)
    monkeypatch.setattr("xyzrender.readers._read_frame_sources", unread)
    monkeypatch.setattr("graphrc.load_trajectory", unread)
    monkeypatch.setattr("graphrc.run_vib_analysis", unread)

    with pytest.raises(ValueError, match=match):
        render_gif(STRUCTURES / "sn2.out", output=tmp_path / "bad.gif", **kwargs)
    if "vib_frames" in kwargs:
        with pytest.raises(ValueError, match=match):
            load("unused.xyz", vibration_mode=0, vibration_frames=kwargs["vib_frames"])
    unread.assert_not_called()


def test_render_trajectory_gif_trj_bonds(tmp_path, capture_traj_frames):
    """trj_bonds=True must rebuild graphs per frame, and those graphs must
    survive the orient/rotate transforms and reach the worker."""
    frames = load_trajectory_frames(STRUCTURES / "sn2.v000.xyz")
    render_trajectory_gif(frames=frames, config=RenderConfig(), output=str(tmp_path / "x.gif"), trj_bonds=True)

    seen = capture_traj_frames["frames"]
    assert all("graph" in f for f in seen), "trj_bonds frames must each carry a 'graph'"
    bond_counts = [f["graph"].number_of_edges() for f in seen]
    # sn2.v000.xyz: bond forms across the SN2 reaction so counts must vary
    assert len(set(bond_counts)) > 1, f"expected varying per-frame bond counts, got {bond_counts}"
    # The graphs must be distinct objects (not all aliased to the last-frame graph)
    assert len({id(f["graph"]) for f in seen}) == len(seen)


# ---------------------------------------------------------------------------
# Non-uniform atom counts across frames (issue #169)
# ---------------------------------------------------------------------------

_VARIABLE_ATOM_FRAMES = [
    {"symbols": ["H", "H"], "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]},
    {
        "symbols": ["H", "H", "H"],
        "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.80], [0.0, 0.0, 1.60]],
    },
]

_VARIABLE_ATOM_XYZ = """2
frame 0: H2
H  0.000  0.000  0.000
H  0.000  0.000  0.740
3
frame 1: H3
H  0.000  0.000  0.000
H  0.000  0.000  0.800
H  0.000  0.000  1.600
2
frame 2: H2
H  1.000  0.000  0.000
H  1.000  0.000  0.750
2
frame 3: H2
H  0.000  1.000  0.000
H  0.000  1.000  0.730
"""


def test_render_gif_variable_atoms_recommends_opt_in(tmp_path):
    """The public trajectory pipeline explains how to allow intentional count changes."""
    trajectory = tmp_path / "variable.xyz"
    trajectory.write_text(_VARIABLE_ATOM_XYZ)

    message = (
        "Trajectory has non-uniform atom counts: first frame has 2 atoms, "
        "frame 1 has 3. If this is intentional, use --var-atoms"
    )
    with pytest.raises(ValueError, match=re.escape(message)) as exc_info:
        render_gif(trajectory, gif_trj=True, output=tmp_path / "variable.gif")
    assert str(exc_info.value) == message


def test_render_gif_variable_atoms_opt_in_reaches_public_renderer(tmp_path, capture_traj_frames):
    """var_atoms=True renders every independently sized frame through the public API."""
    trajectory = tmp_path / "variable.xyz"
    trajectory.write_text(_VARIABLE_ATOM_XYZ)
    render_gif(trajectory, gif_trj=True, var_atoms=True, orient=False, output=tmp_path / "variable.gif")

    assert [len(frame["symbols"]) for frame in capture_traj_frames["frames"]] == [2, 3, 2, 2]
    assert all("graph" in frame for frame in capture_traj_frames["frames"])


def test_render_trajectory_gif_auto_enables_trj_bonds_for_variable_atoms(tmp_path, capture_traj_frames):
    """Differing atom counts must trigger per-frame graphs even if trj_bonds=False."""
    render_trajectory_gif(
        frames=[dict(f) for f in _VARIABLE_ATOM_FRAMES],
        config=RenderConfig(),
        output=str(tmp_path / "x.gif"),
        trj_bonds=False,
    )

    seen = capture_traj_frames["frames"]
    assert all("graph" in f for f in seen), "variable atom counts must trigger per-frame graphs"
    assert [f["graph"].number_of_nodes() for f in seen] == [2, 3]


def test_render_trajectory_gif_orients_from_matching_reference_frame(tmp_path, capture_traj_frames):
    """Reference orientation must not align a differently sized final frame."""
    frames = [
        {"symbols": ["C", "N", "O"], "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]},
        {
            "symbols": ["C", "N", "O", "H"],
            "positions": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]],
        },
    ]
    reference = make_graph(
        list(zip(frames[0]["symbols"], [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], strict=True))
    )

    render_trajectory_gif(
        frames=frames,
        config=RenderConfig(auto_orient=False),
        output=str(tmp_path / "oriented.gif"),
        reference_graph=reference,
    )

    assert [len(frame["positions"]) for frame in capture_traj_frames["frames"]] == [3, 4]
    np.testing.assert_allclose(
        capture_traj_frames["frames"][0]["positions"],
        [[2 / 3, 0.0, 0.0], [2 / 3, 1.0, 0.0], [-1 / 3, 0.0, 0.0]],
        atol=1e-12,
    )

    with pytest.raises(ValueError, match="reference graph and source frame to have the same atom count"):
        render_trajectory_gif(
            frames=frames,
            config=RenderConfig(auto_orient=False),
            output=str(tmp_path / "wrong-reference.gif"),
            reference_graph=reference,
            reference_frame=1,
        )

    mismatched_reference = reference.copy()
    mismatched_reference.nodes[1]["symbol"] = "O"
    mismatched_reference.nodes[2]["symbol"] = "N"
    with pytest.raises(ValueError, match="same atom order"):
        render_trajectory_gif(
            frames=frames,
            config=RenderConfig(auto_orient=False),
            output=str(tmp_path / "wrong-order.gif"),
            reference_graph=mismatched_reference,
        )


def test_render_trajectory_frame_filters_detected_nci_types(tmp_path):
    graph = make_graph([("C", (0.0, 0.0, 0.0)), ("C", (1.4, 0.0, 0.0))])
    frame = {"symbols": ["C", "C"], "positions": [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]}
    analyzer = Mock()
    analyzer.detect.return_value = [
        NCIData("hbond", (0,), (1,), (), {}, 1.0),
        NCIData("pi_pi_parallel", (0,), (1,), (), {}, 1.0),
    ]
    captured = {}

    def _build(source, ncis):
        captured["types"] = [nci.type for nci in ncis]
        return source

    with (
        patch("xyzgraph.nci.build_nci_graph", side_effect=_build),
        patch("xyzrender.gif._prepare_frame"),
    ):
        _render_traj_frame(
            (0, frame, None),
            graph,
            RenderConfig(),
            SceneState(),
            analyzer,
            None,
            False,
            frozenset({"hbond", "hbond_bifurcated", "hb_pi"}),
            None,
            spool_dir=str(tmp_path),
        )

    assert captured["types"] == ["hbond"]


# ---------------------------------------------------------------------------
# render_gif API — rotation GIF via public API
# ---------------------------------------------------------------------------


def test_api_render_gif_rotation_true_uses_y_axis(tmp_path):
    with patch("xyzrender.gif._render_rotation_gif") as mock_render:
        render_gif(_tiny_molecule(), gif_rot=True, output=tmp_path / "true.gif")

    assert mock_render.call_args.kwargs["axis"] == "y"


@pytest.mark.parametrize("preloaded", [False, True])
def test_render_gif_rotation_filters_detected_nci_types(tmp_path, preloaded):
    path = STRUCTURES / "bimp.v000.xyz"
    molecule = load(path) if preloaded else None
    source = molecule if molecule is not None else path
    with patch("xyzrender.gif._render_rotation_gif") as mock_render:
        render_gif(source, gif_rot="y", nci=["hb"], output=tmp_path / "nci.gif")

    graph = mock_render.call_args.args[0].model.graph
    nci_types = {data["nci_type"] for *_edge, data in graph.edges(data=True) if data.get("NCI")}
    assert nci_types == {"hbond_bifurcated"}
    if molecule is not None:
        assert not any(data.get("NCI") for *_edge, data in molecule.graph.edges(data=True))


def test_render_gif_rotation_detects_ncis_after_atom_filtering(tmp_path):
    with patch("xyzrender.gif._render_rotation_gif") as mock_render:
        render_gif(
            STRUCTURES / "bimp.v000.xyz",
            gif_rot="y",
            nci="pi",
            only="1-172",
            output=tmp_path / "nci.gif",
        )

    graph = mock_render.call_args.args[0].model.graph
    assert any(data.get("NCI") for *_edge, data in graph.edges(data=True))


@pytest.mark.parametrize("gif_bounce", [30.0, (30.0, "x")], ids=["scalar", "axis-tuple"])
def test_api_render_gif_bounce(caffeine, tmp_path, gif_bounce):
    pytest.importorskip("cairosvg", reason="cairosvg required")
    result = render_gif(
        caffeine,
        output=str(tmp_path / "bounce.gif"),
        gif_bounce=gif_bounce,
        rot_frames=4,
        gif_fps=5,
        orient=False,
    )
    assert isinstance(result, GIFResult)
    assert result.path.exists()
    assert result.path.stat().st_size > 0


def test_gifresult_save(caffeine, tmp_path):
    pytest.importorskip("cairosvg", reason="cairosvg required")
    src = str(tmp_path / "src.gif")
    result = render_gif(caffeine, output=src, gif_rot="y", rot_frames=4, gif_fps=5, orient=False)
    assert isinstance(result, GIFResult)
    assert result.path.exists()
    dest = tmp_path / "copy.gif"
    result.save(dest)
    assert dest.exists()
    assert dest.read_bytes() == Path(src).read_bytes()


# ---------------------------------------------------------------------------
# render_gif — style binding and configuration ownership before dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bands", [2, 3])
def test_banded_hydrogens_remain_shaded_with_existing_gif_encoder(tmp_path, bands):
    graph = make_graph([("H", (-0.4, 0.0, 0.0)), ("H", (0.4, 0.0, 0.0))])
    cfg = build_config("cartoon", gradient=False, gradient_bands=4, canvas_size=120, fog=False, orient=False)
    output = tmp_path / "hydrogens.gif"
    render_gif(
        Molecule(graph), config=cfg, gradient="bands", gradient_bands=bands, gif_rot="y", rot_frames=4, output=output
    )
    with Image.open(output) as image:
        pixels = np.asarray(image.convert("RGB")).reshape(-1, 3)
        shades, counts = np.unique(pixels, axis=0, return_counts=True)
        neutral = (shades[:, 0] == shades[:, 1]) & (shades[:, 1] == shades[:, 2])
        broad_gray_regions = neutral & (counts > 100) & (shades[:, 0] > 160) & (shades[:, 0] < 245)
        assert np.count_nonzero(broad_gray_regions) >= bands
    assert cfg.gradient is False
    assert cfg.gradient_bands == 4
    cfg.gradient_bands = 1
    with pytest.raises(ValueError, match="gradient_bands"):
        render_gif(Molecule(graph), config=cfg, gif_rot="y", output=tmp_path / "invalid.gif")
    assert not (tmp_path / "invalid.gif").exists()


def test_render_gif_rotation_binds_style_requests(tmp_path):
    """Style requests bind before dispatch, including an overlay block without geometry."""
    cm, captured = _capture_rotation_cfg()
    with cm:
        render_gif(
            _tiny_molecule(),
            gif_rot="y",
            vector_color="red",
            overlay_config=OverlayConfig(color="#abcdef"),
            hull=True,
            hull_color="#deadbe",
            glow=[1, 2],
            output=tmp_path / "x.gif",
        )
    cfg = captured["cfg"]
    assert cfg.vector_color == resolve_color("red")
    assert cfg.overlay.color == "#abcdef"
    assert cfg.show_convex_hull
    assert "#deadbe" in cfg.hull_colors
    assert cfg.glow_indices == [0, 1]


@pytest.mark.parametrize("cube_color", [("cyan", "magenta"), "cyan,magenta"])
def test_render_gif_rot_applies_surface_overrides(tmp_path, cube_color):
    """Resolve actual MO parameters and commit unified cube_color / opacity before frame dispatch."""
    mol = _tiny_molecule()
    mol.cube_data = make_cube(
        np.zeros((2, 2, 2)),
        step=1.0,
        atoms=[(data["symbol"], data["position"]) for _, data in mol.graph.nodes(data=True)],
        dtype=float,
    )
    with patch("xyzrender.gif._render_rotation_gif") as worker:
        render_gif(
            mol,
            gif_rot="y",
            config={"surface_opacity": 0.37},
            mo=True,
            cube_color=cube_color,
            iso=0.03,
            output=str(tmp_path / "x.gif"),
        )
    (binding,) = worker.call_args.kwargs["surfaces"]
    assert binding.cube is mol.cube_data
    assert binding.params.pos_color == "cyan"
    assert binding.params.neg_color == "magenta"
    assert binding.params.isovalue == 0.03
    assert worker.call_args.args[0].config.surface_opacity == 0.37


@pytest.mark.parametrize("surface", ["mo", "dens"])
@pytest.mark.parametrize("animated", [False, True])
def test_surface_requires_volume(surface, animated, tmp_path):
    fn = partial(render_gif, gif_rot="y", output=tmp_path / "x.gif") if animated else render
    with pytest.raises(ValueError, match=f"{surface}=True requires a .cube"):
        fn(_tiny_molecule(), mo=surface == "mo", dens=surface == "dens")


@pytest.mark.parametrize("overlay", [False, True])
def test_render_gif_rotation_owns_config_overrides(tmp_path, overlay):
    """Static-style overrides and ownership survive ordinary and overlay rotations."""
    mol = _tiny_molecule()
    cfg = RenderConfig()
    cfg.auto_align = True  # default-true; verify False overrides
    cfg.hide_bonds = cfg.haptic = cfg.transparent = cfg.dof = cfg.cmap_symm = cfg.cbar = True

    cm_rot, captured = _capture_rotation_cfg()
    with patch("xyzrender.overlay.align", side_effect=AssertionError("auto_align=False must skip alignment")), cm_rot:
        render_gif(
            mol,
            config=cfg,
            gif_rot="y",
            overlay=mol if overlay else None,
            auto_align=False,
            hide_bonds=False,
            haptic=False,
            transparent=False,
            dof=False,
            cmap_symm=False,
            cbar=False,
            bond_width=13,
            labels=[["1", "Hello world"]],
            idx="n",
            vdw="H",
            atom_opacity={1: 0.4},
            nci_bonds=[(1, 2)],
            output=str(tmp_path / "x.gif"),
        )
    assert captured["cfg"].auto_align is False
    assert [annotation.text for annotation in captured["cfg"].annotations] == ["Hello world"]
    assert captured["cfg"].show_indices
    assert captured["cfg"].idx_format == "n"
    assert captured["cfg"].bond_width == 13
    for name in ("hide_bonds", "haptic", "transparent", "dof", "cmap_symm", "cbar"):
        assert getattr(captured["cfg"], name) is False
        assert getattr(cfg, name) is True
    assert captured["cfg"].nci_bonds == [(0, 1)]
    graph = captured["scene"].model.graph
    assert graph.nodes[1]["_xyzrender_atom_appearance"].vdw
    assert graph.nodes[0]["_xyzrender_atom_appearance"].opacity == 0.4
    assert cfg.auto_align is True
    assert cfg.annotations == []
    assert cfg.vdw_indices is None


@pytest.mark.parametrize(
    ("mode", "renderer"),
    [
        ({"gif_ts": True, "ts_bonds": []}, "_render_vibration_gif"),
        ({"gif_trj": True}, "render_trajectory_gif"),
        ({"gif_rot": True}, "_render_rotation_gif"),
        ({"gif_diffuse": True, "gif_rot": "-121", "diffuse_frames": 2}, "_render_diffuse_gif"),
    ],
    ids=["ts", "trj", "rot", "diffuse"],
)
def test_render_gif_loads_once(tmp_path, mode, renderer):
    source = tmp_path / "charged.xyz"
    header = (
        'Lattice="0 2 0 -3 1 0 0 0 4" charge=-1 multiplicity=1'
        if renderer == "_render_diffuse_gif"
        else "charge=-1 multiplicity=1"
    )
    source.write_text(f"1\n{header}\nCl 0 0 0\n" * 2)
    with (
        patch(
            f"xyzrender.gif.{renderer}",
            wraps=getattr(gif, renderer) if renderer == "_render_diffuse_gif" else None,
        ) as mock_render,
        patch("xyzrender.gif._parallel_render", return_value=[]) as parallel,
        patch("xyzrender.gif._stitch_gif"),
        patch("xyzrender.readers._iter_xyz_sources", wraps=readers._iter_xyz_sources) as mock_parse,
        patch("xyzrender.readers.build_graph", wraps=readers.build_graph) as mock_build,
    ):
        render_gif(source, **mode, config="default", output=tmp_path / "path.gif")

    mock_render.assert_called_once()
    mock_parse.assert_called_once()
    mock_build.assert_called_once()
    assert mock_build.call_args.kwargs["charge"] == -1
    assert mock_build.call_args.kwargs["multiplicity"] == 1
    if renderer == "_render_diffuse_gif":
        np.testing.assert_allclose(
            parallel.call_args.args[0].keywords["rotation_axis"], np.array([-3, 2, 2]) / np.sqrt(17)
        )
        assert [item[2] for item in parallel.call_args.args[1]] == [0.0, -180.0]


# ---------------------------------------------------------------------------
# render_gif — bound radius fitting and overlay alignment
# ---------------------------------------------------------------------------


def test_render_gif_rot_applies_radius_scale(tmp_path):
    """Fitting consumes the actual region and radius-scaled atom appearance."""
    cm_rot, captured = _capture_rotation_cfg()
    with cm_rot:
        render_gif(
            _tiny_molecule(),
            gif_rot="y",
            orient=False,
            regions=[("H", RenderConfig(atom_scale=2.0))],
            radius_scale=[("H", 25.0)],
            output=str(tmp_path / "x.gif"),
        )
    prepared = captured["scene"]
    scene = drawing_scene(prepared.model.graph, prepared.config, prepared.legend)
    positions = np.array([data["position"] for _, data in scene.graph.nodes(data=True)])
    radius = scene.graph.nodes[1][ATOM_APPEARANCE].radius
    assert radius > 2.0
    bounds = scene_bounds(scene, rotation_axis=np.array([0.0, 1.0, 0.0]), rotation_center=positions.mean(axis=0))
    span, center = animation_viewport([bounds], tuple(positions.mean(axis=0)[:2]))
    assert np.abs(positions[:, :2] - center).max() + radius <= span / 2


@pytest.mark.parametrize("var_atoms", [False, True])
def test_trajectory_gif_preserves_electronic_state(tmp_path, monkeypatch, var_atoms):
    source = tmp_path / "charged.xyz"
    source.write_text("1\ncharge=-1 multiplicity=1\nCl 0 0 0\n1\ncharge=0 multiplicity=2\nCl 1 2 3\n")
    captured = {}
    render_trajectory = gif.render_trajectory_gif
    monkeypatch.setattr(gif, "render_trajectory_gif", lambda **kwargs: captured.update(kwargs))
    reference = load(source, quick=True).graph.copy()
    reference.graph.update(total_charge=7, multiplicity=9)

    render_gif(source, gif_trj=True, var_atoms=var_atoms, reference_graph=reference, output=tmp_path / "path.gif")

    sources = [frame["_source"] for frame in captured["frames"]]
    assert [(item.charge, item.multiplicity) for item in sources] == [(-1, 1), (0, 2)]
    assert [item.data.atoms for item in sources] == [[("Cl", (0.0, 0.0, 0.0))], [("Cl", (1.0, 2.0, 3.0))]]
    inherited_types = frozenset({"hbond"})
    captured["frames"][0]["_source"] = replace(sources[0], nci_types=inherited_types)
    captured["frames"][1]["_source"] = replace(sources[1], nci_types=None)
    with (
        patch("xyzrender.gif._render_frames", return_value=[]) as worker,
        patch("xyzrender.gif._stitch_gif"),
        patch("xyzrender.nci_filter.resolve_nci_types", wraps=resolve_nci_types) as resolve,
    ):
        render_trajectory(**captured)
        frames = worker.call_args.args[1]
        assert [(frame["graph"].graph["total_charge"], frame["graph"].graph["multiplicity"]) for frame in frames] == [
            (-1, 1),
            (0, 2),
        ]
        assert worker.call_args.kwargs["nci_types"] is inherited_types
        resolve.assert_not_called()
        explicit = captured.copy()
        explicit["detect_nci"] = "pi"
        render_trajectory(**explicit)
        assert worker.call_args.kwargs["nci_types"] == NCI_GROUPS["pi"]
        resolve.assert_called_once_with("pi")

    mol = load(
        source, trajectory=True, var_atoms=var_atoms, charge=-1, multiplicity=1, kekule=True, rebuild=True, quick=True
    )
    sources = mol._trajectory_sources
    source.unlink()
    render_gif(mol, gif_trj=True, reference_graph=reference, output=tmp_path / "retained.gif")
    assert mol._trajectory_sources is sources
    assert [(item.charge, item.multiplicity, item.kekule, item.rebuild, item.quick) for item in sources] == [
        (-1, 1, True, True, True),
        (-1, 1, True, True, True),
    ]
    assert captured["frames"][0]["_source"] is sources[0]
    assert captured["frames"][1]["_source"] is sources[1]


@pytest.mark.parametrize("from_path", [False, True], ids=["molecule", "path"])
def test_rotation_preserves_molecule_data(tmp_path, monkeypatch, from_path):
    source = tmp_path / "cell.xyz"
    source.write_text('2\nLattice="5 0 0 0 5 0 0 0 5" charge=0 multiplicity=1\nH 0 0 0\nH 0.74 0 0\n')
    mol = api.load(source)
    assert mol.cell_data is not None
    captured = {}

    def _capture(scene, **kwargs):
        captured.update(graph=scene.model.graph, config=scene.config, state=scene.state)
        scene.model.graph.nodes[0]["position"] = (9.0, 9.0, 9.0)
        scene.state.cell_data.lattice[:] = 9.0

    monkeypatch.setattr(gif, "_render_rotation_gif", _capture)
    monkeypatch.setattr(api, "load", lambda _, **_options: mol)
    api.render_gif(source if from_path else mol, gif_rot=True, ghosts=False, output=tmp_path / "path.gif")

    assert captured["graph"] is not mol.graph
    assert captured["state"].cell_data is not mol.cell_data
    assert captured["config"].show_cell
    np.testing.assert_array_equal(mol.graph.nodes[0]["position"], (0.0, 0.0, 0.0))
    np.testing.assert_array_equal(mol.cell_data.lattice, np.eye(3) * 5)


@pytest.mark.parametrize("orientation", ["none", "pca", "reference"])
@pytest.mark.parametrize("axis", [None, "z"])
def test_normal_mode_transforms_preserve_stationary_atom(tmp_path, orientation, axis):
    """Exercise frame workers: camera transforms must preserve a mode's fixed pivot."""
    equilibrium = np.array([[2.0, 3.0, 0.0], [3.4, 3.0, 0.0], [2.0, 4.4, 0.0]])
    frames = []
    for displacement in [0.0, 0.1, 0.0, -0.1]:
        positions = equilibrium.copy()
        positions[1] += [displacement, 2 * displacement, displacement]
        frames.append({"symbols": ["C", "C", "C"], "positions": positions.tolist()})
    reference = None
    if orientation == "reference":
        rotated = equilibrium[:, [1, 0, 2]] * [-1, 1, 1]
        reference = make_graph([("C", p) for p in rotated])
    rendered = []

    def capture(scene, **_kwargs):
        rendered.append(np.array([scene.graph.nodes[i]["position"] for i in range(3)]))
        return "<svg />"

    with (
        patch("graphrc.load_trajectory", return_value={"frames": frames, "frequencies": [100.0]}),
        patch("graphrc.run_vib_analysis", side_effect=AssertionError("normal modes must not run TS analysis")),
        patch("xyzrender.gif._collect_jobs", side_effect=_serial_jobs),
        patch("xyzrender.gif._paint_svg", side_effect=capture),
        patch("xyzrender.gif.svg_to_png_bytes", return_value=b"png"),
        patch("xyzrender.gif._stitch_gif"),
    ):
        mol = load_vibration_source("mode.out", mode=0, analyse=False)
        render_gif(
            mol,
            config=RenderConfig(auto_orient=orientation != "none"),
            output=str(tmp_path / "mode.gif"),
            gif_vib=0,
            reference_graph=reference,
            gif_rot=axis,
            rot_frames=4 if axis else 120,
        )
    center = equilibrium.mean(axis=0) if orientation == "none" else np.zeros(3)
    stationary = rendered[0][0]
    for i, positions in enumerate(rendered):
        angle = i * np.pi / 2 if axis else 0.0
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        expected = center + rotation @ (stationary - center)
        np.testing.assert_allclose(positions[0], expected, atol=1e-12)
    if orientation == "reference":
        np.testing.assert_allclose(rendered[0], rotated - rotated.mean(axis=0), atol=1e-12)


@pytest.mark.parametrize("normal_mode", [False, True])
def test_vibration_reference_file_roundtrip(tmp_path, normal_mode):
    """Python ref= saves and reloads orientation before vibration dispatch."""
    frame = {"symbols": ["C", "C", "C"], "positions": [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 1.4, 0.2]]}
    source = _mode_source(tmp_path, frame)
    graph = make_graph([("C", p) for p in frame["positions"]])
    trajectory = {"frames": [frame], "frequencies": [100.0]}
    reference_path = tmp_path / "reference.xyz"
    with (
        patch("graphrc.load_trajectory", return_value=trajectory),
        patch("graphrc.run_vib_analysis", return_value={"graph": {"ts_graph": graph}, "trajectory": trajectory}),
        patch("xyzrender.gif._render_vibration_gif") as worker,
    ):
        render_gif(
            source,
            gif_vib=0 if normal_mode else None,
            gif_ts=not normal_mode,
            ref=reference_path,
            reference_graph=graph,
            output=tmp_path / "first.gif",
        )
        assert reference_path.is_file()
        saved = worker.call_args.kwargs["mol"].graph
        saved_positions = np.array([d["position"] for _, d in saved.nodes(data=True)])
        render_gif(
            source,
            gif_vib=0 if normal_mode else None,
            gif_ts=not normal_mode,
            ref=reference_path,
            reference_graph=graph,
            orient=True,
            output=tmp_path / "second.gif",
        )
        loaded = worker.call_args.kwargs["mol"].graph
        np.testing.assert_allclose([d["position"] for _, d in loaded.nodes(data=True)], saved_positions, atol=1e-6)
        assert worker.call_args.kwargs["config"].auto_orient is False
        assert worker.call_args.kwargs["reference_graph"] is None


@pytest.mark.parametrize("axis_name", ["x", "y", "z", "xy", "xz", "yz", "yx", "zx", "zy"])
@pytest.mark.parametrize("fixed_pivot", [False, True])
def test_rotating_camera_contains_atom_and_cell_orbits(axis_name, fixed_pivot):
    """Visible cell corners follow the atom pivot for either rotation policy."""
    frames = [
        {"symbols": ["C", "C"], "positions": [[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0]]},
        {"symbols": ["C", "C"], "positions": [[-9.0, 1.0, 2.0], [12.0, -1.0, -1.0]]},
    ]
    cell = CellData(np.diag([4.0, 7.0, 3.0]), np.array([22.0, 10.0, -4.0]))
    corners = cell.cell_origin + np.array(list(product((0, 1), repeat=3))) @ cell.lattice
    axis, _sign = _rotation_axis(axis_name, lattice=None)
    reference = frames[0] if fixed_pivot else None
    expected_center = (
        np.asarray(reference["positions"]).mean(axis=0)
        if reference
        else np.mean([frame["positions"] for frame in frames], axis=(0, 1))
    )
    center = _frame_center(
        frames, RenderConfig(), SceneState(cell_data=cell), rotation_axis=axis, reference_frame=reference
    )
    np.testing.assert_allclose(center, expected_center[:2])
    bounds = []
    for frame in frames:
        graph = make_graph([("C", p) for p in frame["positions"]])
        cfg = RenderConfig()
        scene = drawing_scene(graph, cfg, bind_appearance(graph, cfg), SceneState(cell_data=cell))
        pivot = (
            np.asarray(reference["positions"], dtype=float).mean(axis=0)
            if reference
            else np.asarray(frame["positions"], dtype=float).mean(axis=0)
        )
        bounds.append(scene_bounds(scene, rotation_axis=axis, rotation_center=pivot))
    span, fitted_center = animation_viewport(bounds, center)
    cfg.fixed_span, cfg.fixed_center = span, fitted_center
    scale, _cx, _cy, width, height = fit_scene(scene)
    assert width == height == cfg.canvas_size
    for frame in frames:
        positions = np.asarray(frame["positions"])
        pivot = np.asarray(reference["positions"]).mean(axis=0) if reference else positions.mean(axis=0)
        bound = np.vstack((positions, corners))
        for angle in range(0, 360, 5):
            rotated = (bound - pivot) @ _axis_angle_matrix(axis, angle).T + pivot
            extent = np.abs(rotated[:, :2] - fitted_center).max()
            # A cell corner may attain the exact footprint edge; canvas padding remains outside it.
            assert extent <= span / 2 + 1e-12
            assert extent * scale <= width / 2 - cfg.padding + 1e-10


def test_frame_motion_uses_physical_pivot_for_attached_geometry(tmp_path):
    positions = [[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
    graph = make_graph([("C", p) for p in positions], diagnostic_callback=lambda: None)
    vector = VectorArrow(origin=np.array([4.0, 0.0, 0.0]), vector=np.array([1.0, 0.0, 0.0]))
    cell = CellData(lattice=np.array([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 4.0]]))
    cfg = RenderConfig(vectors=[vector])
    state = SceneState(pore_centroids=[(4.0, 2.0, 0.0)], cell_data=cell)

    def decorated(source, _ncis):
        result = source.copy()
        result.add_node(2, symbol="*", position=(4.0, 2.0, 0.0))
        return result

    with (
        patch("xyzgraph.nci.build_nci_graph", side_effect=decorated),
        patch("xyzrender.gif.drawing_scene", wraps=drawing_scene) as terminal,
    ):
        _render_traj_frame(
            (0, {"symbols": ["C", "C"], "positions": positions}, 90.0),
            graph,
            cfg,
            state,
            nci_analyzer=None,
            fixed_ncis=[],
            detect_nci_per_frame=False,
            nci_types=None,
            rotation_axis=np.array([0.0, 0.0, 1.0]),
            spool_dir=str(tmp_path),
        )
    prepared = terminal.call_args.args[0]
    assert prepared.graph["diagnostic_callback"] is graph.graph["diagnostic_callback"]
    np.testing.assert_array_equal([prepared.nodes[i]["position"] for i in range(3)], [*positions, [4, 2, 0]])
    np.testing.assert_array_equal([graph.nodes[i]["position"] for i in range(2)], positions)
    with (tmp_path / "0.pickle").open("rb") as source:
        scene = pickle.load(source)
    rendered = scene.graph
    assert set(rendered.graph) == {"aromatic_rings"}
    np.testing.assert_allclose(
        [rendered.nodes[i]["position"] for i in range(3)], [[3, -1, 0], [3, 1, 0], [1, 1, 0]], atol=1e-12
    )
    np.testing.assert_allclose(scene.config.vectors[0].origin, [3, 1, 0], atol=1e-12)
    np.testing.assert_allclose(scene.config.vectors[0].vector, [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(scene.state.pore_centroids, [[1, 1, 0]], atol=1e-12)
    np.testing.assert_allclose(scene.state.cell_data.lattice, [[0, 2, 0], [-3, 1, 0], [0, 0, 4]], atol=1e-12)
    np.testing.assert_allclose(scene.state.cell_data.cell_origin, [3, -3, 0], atol=1e-12)
    assert scene.config.vectors[0] is not vector
    np.testing.assert_array_equal(vector.origin, [4, 0, 0])
    np.testing.assert_array_equal(vector.vector, [1, 0, 0])
    np.testing.assert_array_equal(cell.cell_origin, [0, 0, 0])
    assert state.pore_centroids == [(4.0, 2.0, 0.0)]


@pytest.mark.parametrize(("width", "background"), [(240, None), (800, "#ffffff")])
def test_frequency_label_header_preserves_entire_wide_frame(width, background):
    height = round(width * 0.6)
    frame = Image.new("RGBA", (width, height), background or (0, 0, 0, 0))
    # A colorbar can occupy the top of a wide frame. No label pixels may
    # overwrite it, and composing a caption must not rescale the scene.
    ImageDraw.Draw(frame).rectangle((width * 3 // 4, 0, width - 1, height - 1), fill="red")
    source = BytesIO()
    frame.save(source, format="PNG")
    labelled = Image.open(
        BytesIO(
            _add_png_label(
                source.getvalue(),
                "\u03bd\u0303 = 320.9 cm⁻¹",
                RenderConfig(canvas_size=width, background=background, label_font_size=40),
            )
        )
    ).convert("RGBA")
    header_height = labelled.height - frame.height
    assert labelled.width == frame.width
    assert header_height > 0
    np.testing.assert_array_equal(labelled.crop((0, header_height, labelled.width, labelled.height)), frame)
    header = np.asarray(labelled)[:header_height]
    ink = np.any(header[:, :, :3] < 128, axis=2) & (header[:, :, 3] > 128)
    y, x = np.where(ink)
    assert len(x) > 0  # visible glyphs, including on a transparent background
    assert x.min() > 0
    assert x.max() < width - 1
    assert y.min() > 0
    assert y.max() < header_height - 1


def test_missing_bond_maps_render_in_rotation_and_rebuilt_trajectory_frames(tmp_path, capture_painted_svgs):
    path = tmp_path / "separated.xyz"
    path.write_text("3\nseparated\nH 0 6 0\nC -2 0 0\nO 2 0 0\n" * 2)
    cmap_file = tmp_path / "pairs.txt"
    cmap_file.write_text("2 3 1\n")
    config = RenderConfig(
        canvas_size=320, cmap_range=(0, 1), cmap_palette="viridis", fog=False, gradient=False, auto_orient=False
    )
    mol = load(path)
    for name in ("rotation", "trajectory"):
        capture_painted_svgs.clear()
        output = tmp_path / f"{name}.gif"
        if name == "rotation":
            render_gif(mol, config=config, gif_rot="z", rot_frames=2, only="2,3", bond_cmap=cmap_file, output=output)
        else:
            config.bond_cmap = {(1, 2): 1.0}
            render_gif(path, config=config, gif_trj=True, trj_bonds=True, nci=True, output=output)
        assert len(capture_painted_svgs) == 2
        expected = bond_color_hex(1, "viridis", 0, 1)
        for svg in capture_painted_svgs:
            root = ET.fromstring(svg)
            assert any(el.get("stroke") == expected and "stroke-dasharray" in el.attrib for el in root.iter())
        image = Image.open(BytesIO(output.read_bytes())).convert("RGB")
        r, g, b = tuple(int(expected[i : i + 2], 16) for i in (1, 3, 5))
        pixels = np.asarray(image, dtype=int)
        assert np.abs(pixels - (r, g, b)).sum(axis=2).min() < 60
    assert not mol.graph.edges


@pytest.mark.parametrize("mode", ["trajectory", "manual_ts"])
def test_dynamic_global_bond_requests_render_without_changing_source(tmp_path, monkeypatch, capture_painted_svgs, mode):
    path = tmp_path / "water-helium.xyz"
    path.write_text("4\nwater and helium\nO 0 0 0\nH .96 0 0\nH -.24 .93 0\nHe .96 3.5 0\n" * 2)
    mol = load(path, trajectory=mode == "trajectory", vibration_mode=0 if mode == "manual_ts" else None)
    assert set(mol.graph.edges) == {(0, 1), (0, 2)}
    before = mol.copy()
    sources = mol._trajectory_sources if mol._vibration is None else mol._vibration.sources
    source_atoms = copy.deepcopy([source.data.atoms for source in sources])
    monkeypatch.setattr(gif, "svg_to_png_bytes", lambda *_args, **_kwargs: b"png")
    monkeypatch.setattr(gif, "_stitch_gif", lambda *_args: None)
    render_gif(
        mol,
        gif_trj=mode == "trajectory",
        gif_ts=mode == "manual_ts",
        trj_bonds=mode == "trajectory",
        ts_bonds=[],
        orient=False,
        gradient=False,
        fog=False,
        canvas_size=160,
        bond_outline_width=0,
        hy=True,
        unbond=["1-2"],
        bond=["2-4"],
        output=tmp_path / "display.gif",
    )

    assert len(capture_painted_svgs) == 2
    for svg in capture_painted_svgs:
        lines = [element for element in ET.fromstring(svg).iter() if element.tag.endswith("}line")]
        assert any(line.get("x1") == line.get("x2") for line in lines), svg  # new vertical H-He bond
        assert not any(line.get("y1") == line.get("y2") for line in lines)  # removed horizontal O-H bond
    assert nx.utils.graphs_equal(mol.graph, before.graph)
    assert [source.data.atoms for source in sources] == source_atoms


@pytest.mark.parametrize("bond_map", [{(0, 1): 0.5}, {}])
def test_render_gif_rejects_conflicting_maps_without_writing_output(ethanol, tmp_path, bond_map):
    output = tmp_path / "conflicting.gif"
    with pytest.raises(ValueError, match="Atom and bond colormaps are mutually exclusive"):
        render_gif(ethanol, config=RenderConfig(atom_cmap={0: 0.2}), bond_cmap=bond_map, gif_rot="y", output=output)
    assert not output.exists()


def test_add_png_label_transparent_and_none_background():
    pytest.importorskip("cairosvg", reason="cairosvg required")
    base = Image.new("RGBA", (80, 60), (0, 0, 0, 0))
    buf = BytesIO()
    base.save(buf, format="PNG")
    base_png = buf.getvalue()

    for cfg in (
        RenderConfig(transparent=True, background="#ffffff"),
        RenderConfig(transparent=False, background="none"),
        RenderConfig(transparent=False, background="transparent"),
    ):
        _render_label_header.cache_clear()
        out = _add_png_label(base_png, "300 cm-1", cfg)
        out2 = _add_png_label(base_png, "300 cm-1", cfg)
        assert _render_label_header.cache_info().hits == 1
        img = Image.open(BytesIO(out)).convert("RGBA")
        assert img.width == 80
        assert img.height > 60
        assert img.getpixel((0, 0)) == (0, 0, 0, 0)
        assert out2 == out


def test_render_gif_temp_output_closes_fd(ethanol, monkeypatch):
    closed: list[int] = []
    real_mkstemp = tempfile.mkstemp
    real_close = os.close
    created_fds: list[int] = []

    def track_mkstemp(*args, **kwargs):
        fd, path = real_mkstemp(*args, **kwargs)
        created_fds.append(fd)
        return fd, path

    def track_close(fd):
        closed.append(fd)
        return real_close(fd)

    monkeypatch.setattr(tempfile, "mkstemp", track_mkstemp)
    monkeypatch.setattr(os, "close", track_close)
    monkeypatch.setattr(gif, "_render_rotation_gif", lambda *args, **kwargs: None)

    mol = ethanol.copy()
    mol._input = None  # force temp-path branch
    result = render_gif(mol, gif_rot="y", orient=False)
    try:
        assert len(created_fds) == 1
        assert created_fds[0] in closed
    finally:
        result.path.unlink(missing_ok=True)


def test_diffuse_frames_anchor_pinning_bonds_and_reverse():
    # Include an atom exactly at the centroid (0, 0, 0) to exercise the at_center branch
    g = make_graph([("C", (0.0, 0.0, 0.0)), ("H", (1.0, 0.0, 0.0)), ("H", (-1.0, 0.0, 0.0))], [(0, 1), (0, 2)])

    # Forward scatter with anchor={0}: frame 0 is exact equilibrium, anchor 0 never moves
    fwd = diffuse_frames(g, n_frames=6, noise=0.2, bonds="fade", reverse=False, seed=7, anchor={0})
    assert len(fwd) == 6
    np.testing.assert_allclose(fwd[0]["positions"], [(0, 0, 0), (1, 0, 0), (-1, 0, 0)], atol=1e-12)
    assert fwd[0]["hull_opacity_factor"] == pytest.approx(1.0)
    assert fwd[-1]["hull_opacity_factor"] == pytest.approx(0.0)
    for frame in fwd:
        np.testing.assert_allclose(frame["positions"][0], (0.0, 0.0, 0.0), atol=1e-12)
    assert any(op < 1.0 for op in fwd[-1]["bond_opacities"].values())

    # Reverse assembly: final frame matches equilibrium
    rev = diffuse_frames(g, n_frames=6, noise=0.2, bonds="fade", reverse=True, seed=7, anchor={0})
    np.testing.assert_allclose(rev[-1]["positions"], [(0, 0, 0), (1, 0, 0), (-1, 0, 0)], atol=1e-12)

    # bonds="hide" zeroes every bond opacity and omits hull_opacity_factor
    hidden = diffuse_frames(g, n_frames=4, noise=0.1, bonds="hide", reverse=False, seed=7)
    assert all(op == 0.0 for op in hidden[0]["bond_opacities"].values())
    assert "hull_opacity_factor" not in hidden[0]


def test_stitch_gif_opaque_mixed_tail_and_mid_trajectory_color(tmp_path):
    """_stitch_gif preserves opaque palettes, late transparency, tail frames, and unsampled mid-trajectory colours."""

    def _to_png(im: Image.Image) -> bytes:
        buf = BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    def _patch_png(pos: int, alpha: int = 255) -> bytes:
        im = Image.new("RGBA", (32, 32), (255, 255, 255, alpha))
        im.paste((200, 40, 40, 255), (pos * 2, pos * 2, pos * 2 + 4, pos * 2 + 4))
        return _to_png(im)

    # 1. Global opaque palette (3 frames) + 10-frame opaque & late transparent frame
    opaque_frames = [_patch_png(i, alpha=255) for i in range(10)]
    out_opaque = tmp_path / "opaque.gif"
    _stitch_gif(opaque_frames, str(out_opaque), fps=10)
    with Image.open(out_opaque) as gim:
        assert gim.format == "GIF"
        assert getattr(gim, "n_frames", 1) == 10
        gim.seek(3)
        assert getattr(gim, "disposal_method", None) == 2

    mixed_frames = list(opaque_frames)
    mixed_frames[3] = _patch_png(3, alpha=0)
    out_mixed = tmp_path / "mixed.gif"
    _stitch_gif(mixed_frames, str(out_mixed), fps=10)
    with Image.open(out_mixed) as gim:
        assert getattr(gim, "n_frames", 1) == 10
        gim.seek(3)
        assert getattr(gim, "disposal_method", None) == 2

    # 2. Opaque 10-frame GIF samples tail & avoids phantom pure black on unsampled frame 3
    tail_frames: list[bytes] = []
    for fi in range(10):
        rgb = (20, 40, 100, 255) if fi == 3 else (200, 200, 200, 255) if fi < 6 else (220, 30 + fi * 4, 30, 255)
        tail_frames.append(_to_png(Image.new("RGBA", (16, 16), rgb)))
    out_tail = tmp_path / "tail.gif"
    _stitch_gif(tail_frames, str(out_tail), fps=10)
    with Image.open(out_tail) as gim:
        n_frames = getattr(gim, "n_frames", 1)
        for fi in range(n_frames):
            gim.seek(fi)
            assert gim.convert("RGB").getpixel((8, 8)) != (0, 0, 0)
        gim.seek(n_frames - 1)
        last_px = gim.convert("RGB").getpixel((8, 8))
        assert isinstance(last_px, tuple)
        assert last_px[0] > 180

    # 3. Mid-trajectory new colour on a single unsampled frame survives quantization
    traj_pngs: list[bytes] = []
    for fi in range(15):
        im = Image.new("RGB", (64, 64), (255, 255, 255))
        im.paste((0, 60, 220), (4 + fi * 2, 16, 20 + fi * 2, 32))
        if fi == 7:
            im.paste((240, 20, 20), (36, 36, 52, 52))
        traj_pngs.append(_to_png(im))
    out_traj = tmp_path / "traj_color.gif"
    _stitch_gif(traj_pngs, str(out_traj), fps=10)
    with Image.open(out_traj) as gim:
        assert getattr(gim, "n_frames", 1) == 15
        gim.seek(7)
        arr = np.asarray(gim.convert("RGB"))
        red_px = int(((arr[:, :, 0] > 200) & (arr[:, :, 1] < 60) & (arr[:, :, 2] < 60)).sum())
        assert red_px >= 240


def test_render_rot_frame_reused_worker_does_not_mutate_scene(ethanol, tmp_path):
    """Calling _render_rot_frame repeatedly in the same worker must not accumulate rotations."""
    cfg = build_render_config({}, {})
    g = ethanol.graph.copy()
    legend = bind_appearance(g, cfg)
    scene = drawing_scene(g, cfg, legend)
    orig_pos = np.array([d["position"] for _, d in scene.graph.nodes(data=True)], dtype=float)
    pivot = orig_pos.mean(axis=0)
    axis = np.array([0.0, 1.0, 0.0])

    for idx, angle in ((0, 0.0), (1, 90.0), (2, 0.0)):
        _render_rot_frame(
            (idx, angle),
            scene=scene,
            rotation_axis=axis,
            rotation_center=pivot,
            surfaces=(),
            surface_caches=(),
            spool_dir=str(tmp_path),
        )

    after_pos = np.array([d["position"] for _, d in scene.graph.nodes(data=True)], dtype=float)
    np.testing.assert_allclose(after_pos, orig_pos, atol=1e-12)
    with (tmp_path / "0.pickle").open("rb") as f0, (tmp_path / "2.pickle").open("rb") as f2:
        s0, s2 = pickle.load(f0), pickle.load(f2)
    p0 = np.array([d["position"] for _, d in s0.graph.nodes(data=True)], dtype=float)
    p2 = np.array([d["position"] for _, d in s2.graph.nodes(data=True)], dtype=float)
    np.testing.assert_allclose(p2, p0, atol=1e-12)


def test_gif_label_header_renders_without_cairosvg(monkeypatch):
    """GIF frequency label header uses resvg-py font fallback and does not import cairosvg."""
    _render_label_header.cache_clear()
    real_import = builtins.__import__

    def _no_cairo(name, *args, **kwargs):
        if name == "cairosvg":
            raise ImportError("cairosvg blocked by test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_cairo)
    png = _render_label_header(320, "\u03bd\u0303 = -345.2 cm\u207b\u00b9", 24, 2, 8.0, 48, "#ffffff", "#222222")
    arr = np.array(Image.open(BytesIO(png)).convert("RGBA"))
    assert int((arr[:, :, 3] > 20).sum()) > 100


def test_render_gif_rejects_surf_diffuse_and_esp_without_dens(caffeine, tmp_path):
    with pytest.raises(ValueError, match="only supported with gif_rot"):
        render_gif(caffeine, surf=True, gif_diffuse=True, output=str(tmp_path / "bad.gif"))
    with pytest.raises(ValueError, match="esp= requires a density"):
        render_gif(caffeine, esp=str(tmp_path / "missing.cube"), gif_rot="y", output=str(tmp_path / "bad2.gif"))


def test_nci_worker_reuses_read_only_mapped_grids(tmp_path):
    mol = load(STRUCTURES / "base-pair-dens.cube")
    gradient = parse_cube(STRUCTURES / "base-pair-grad.cube")
    surface = bind_surface(mol, mol.cube_data, NCIParams(), aux_cube=gradient)
    cache = SurfaceCache()
    bound = prime_cube_surface(RenderConfig(), surface, cache)
    spilled = gif._spill_shared_surfaces((bound,), (cache,), tmp_path, threshold=1024)
    (worker,), (restored,) = gif._restore_shared_surfaces(*pickle.loads(pickle.dumps(spilled)))
    assert restored.nci_worker_data is not None
    field, density, batch = restored.nci_worker_data
    assert field is worker.aux_cube
    assert density is worker.cube
    assert batch is not None
    for array in (field.grid_data, density.grid_data, batch.halos):
        assert isinstance(array, np.memmap)
        assert not array.flags.writeable


def test_gif_shared_surfaces_mmap_and_spawn_parity(tmp_path, monkeypatch):
    mo_path = STRUCTURES / "caffeine_homo.cube"
    cache = SurfaceCache()
    surface = bind_surface(load(mo_path), parse_cube(mo_path), MOParams(isovalue=0.05))
    bound = prime_cube_surface(RenderConfig(), surface, cache)

    raw_bytes = len(pickle.dumps(((bound,), (cache,)), protocol=pickle.HIGHEST_PROTOCOL))
    spilled_s, spilled_c = gif._spill_shared_surfaces((bound,), (cache,), tmp_path, threshold=1024)
    assert len(pickle.dumps((spilled_s, spilled_c), protocol=pickle.HIGHEST_PROTOCOL)) < raw_bytes * 0.25

    restored_s, restored_c = gif._restore_shared_surfaces(spilled_s, spilled_c)
    assert restored_s[0].cube is not None
    assert isinstance(restored_s[0].cube.grid_data, np.memmap)
    assert not restored_s[0].cube.grid_data.flags.writeable
    assert bound.cube is not None
    np.testing.assert_array_equal(restored_s[0].cube.grid_data, bound.cube.grid_data)
    assert restored_c[0].mo_lobe_batches

    orig_ppe = cf.ProcessPoolExecutor
    monkeypatch.setattr(
        cf,
        "ProcessPoolExecutor",
        lambda *a, **kw: orig_ppe(*a, mp_context=multiprocessing.get_context("spawn"), **kw),
    )

    def _frames(thr: int, name: str) -> list[np.ndarray]:
        monkeypatch.setattr(gif, "_MMAP_THRESHOLD_BYTES", thr)
        out = tmp_path / name
        render_gif(mo_path, mo=True, gif_rot="y", rot_frames=3, orient=False, canvas_size=120, output=out)
        assert gif._POOL_SHARED_SURFACES.get() is None
        with Image.open(out) as im:
            return [np.array(frame.convert("RGBA")) for frame in ImageSequence.Iterator(im)]

    for a, b in zip(_frames(10**12, "nommap.gif"), _frames(1024, "mmap.gif"), strict=True):
        np.testing.assert_array_equal(a, b)
