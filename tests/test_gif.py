"""Tests for gif.py — rotation axis parsing and GIF rendering."""

import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from xyzrender.types import RenderConfig

STRUCTURES = Path(__file__).parent.parent / "examples" / "structures"


def _serial_jobs(_pool, worker, items, total):
    results = [None] * total
    for item in items:
        owned_worker, owned_item = copy.deepcopy((worker, item))
        idx, value = owned_worker(owned_item)
        results[idx] = value
    return results


def _mode_source(tmp_path, frame, *, charge=0):
    """Give mocked generation a real input with matching ordered identities."""
    from xyzgraph import DATA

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


def test_trajectory_gif_from_stdin(tmp_path):
    from PIL import Image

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
    import os

    from xyzrender import gif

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


def test_trajectory_orientation_uses_matching_frame(tmp_path, monkeypatch):
    from xyzrender import load, render_gif
    from xyzrender.config import bind_appearance
    from xyzrender.readers import load_trajectory_frames
    from xyzrender.types import ATOM_APPEARANCE, RenderConfig

    path = tmp_path / "methane.xyz"
    frame = "5\nmethane\nC 2 0 0\nH 2.63 .63 .63\nH 2.63 -.63 -.63\nH 1.37 .63 -.63\nH 1.37 -.63 .63\n"
    path.write_text(frame * 2)
    original = load_trajectory_frames(path)
    captured = {}

    def capture(graph, frames, config, **_):
        captured["frames"] = frames
        captured["graph"] = graph
        captured["config"] = config
        return []

    monkeypatch.setattr("xyzrender.gif._render_frames", capture)
    monkeypatch.setattr("xyzrender.gif._stitch_gif", lambda *args: None)
    cfg = RenderConfig(auto_orient=True, hide_h=True)
    render_gif(path, gif_trj=True, orient=False, config=cfg, output=tmp_path / "raw.gif")
    for before, after in zip(original, captured["frames"], strict=True):
        np.testing.assert_array_equal(after["positions"], before["positions"])
    assert cfg.auto_orient is True

    reference = load(path).graph
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for node in reference.nodes.values():
        node["position"] = tuple(np.array(node["position"]) @ rotation.T)
    edge = (0, 1)  # a real C-H bond in methane
    reference.edges[edge]["TS"] = True
    render_gif(path, gif_trj=True, config=cfg, reference_graph=reference, output=tmp_path / "rotated.gif")
    for before, after in zip(original, captured["frames"], strict=True):
        positions = np.array(before["positions"])
        center = positions.mean(axis=0)
        np.testing.assert_allclose(after["positions"], (positions - center) @ rotation.T + center, atol=1e-10)
    assert captured["graph"].edges[edge]["TS"] is True
    bind_appearance(captured["graph"], captured["config"])
    assert not captured["graph"].nodes[1][ATOM_APPEARANCE].hidden
    assert all(captured["graph"].nodes[node][ATOM_APPEARANCE].hidden for node in (2, 3, 4))

    mol = load(path, trajectory=True)
    mol._apply_camera(rotation)
    render_gif(mol, gif_trj=True, orient=False, output=tmp_path / "known.gif")
    for before, after in zip(original, captured["frames"], strict=True):
        positions = np.array(before["positions"])
        center = positions.mean(axis=0)
        np.testing.assert_allclose(after["positions"], (positions - center) @ rotation.T + center, atol=1e-10)

    render_gif(path, gif_trj=True, orient=True, output=tmp_path / "automatic.gif")
    automatic = np.array([frame["positions"] for frame in captured["frames"]])
    before = np.array([data["position"] for _, data in mol.graph.nodes(data=True)])
    render_gif(mol, gif_trj=True, orient=True, output=tmp_path / "new-automatic.gif")
    np.testing.assert_allclose([frame["positions"] for frame in captured["frames"]], automatic, atol=1e-10)
    np.testing.assert_array_equal([data["position"] for _, data in mol.graph.nodes(data=True)], before)


# ---------------------------------------------------------------------------
# _rotation_axis — unit tests (no I/O)
# ---------------------------------------------------------------------------


def test_rotation_axis_single():
    from xyzrender.gif import _rotation_axis

    ax, sign = _rotation_axis("x", lattice=None)
    assert np.allclose(ax, [1, 0, 0])
    assert sign == 1.0

    ax, sign = _rotation_axis("y", lattice=None)
    assert np.allclose(ax, [0, 1, 0])

    ax, sign = _rotation_axis("z", lattice=None)
    assert np.allclose(ax, [0, 0, 1])


def test_rotation_axis_negative():
    from xyzrender.gif import _rotation_axis

    ax, sign = _rotation_axis("-y", lattice=None)
    assert np.allclose(ax, [0, 1, 0])
    assert sign == -1.0


def test_rotation_axis_diagonal():
    from xyzrender.gif import _rotation_axis

    ax, _sign = _rotation_axis("xy", lattice=None)
    assert np.allclose(np.linalg.norm(ax), 1.0)
    assert ax[2] == pytest.approx(0.0)

    ax2, _ = _rotation_axis("yx", lattice=None)
    assert not np.allclose(ax, ax2)  # different diagonal


def test_rotation_axis_crystallographic():
    from xyzrender.gif import _rotation_axis

    lat = np.array([[0.0, 2.0, 0.0], [-3.0, 1.0, 0.0], [0.0, 0.0, 4.0]])
    ax, sign = _rotation_axis("-121", lattice=lat)
    assert np.allclose(ax, np.array([-3, 2, 2]) / np.sqrt(17))
    assert sign == -1.0


def test_rotation_axis_crystallographic_requires_lattice():
    from xyzrender.gif import _rotation_axis

    with pytest.raises(ValueError, match="lattice"):
        _rotation_axis("110", lattice=None)


# ---------------------------------------------------------------------------
# Raw GIF entry points — real output and input ownership
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("motion", ["rotation", "diffuse"])
def test_raw_gif_owns_input_and_emits_requested_orientation(tmp_path, motion):
    import networkx as nx
    from PIL import Image

    from xyzrender.gif import render_diffuse_gif, render_rotation_gif
    from xyzrender.types import CellData, RenderConfig

    graph = nx.Graph()
    graph.add_node(0, symbol="C", position=(0.0, -2.0, 0.0))
    graph.add_node(1, symbol="O", position=(0.0, 2.0, 0.0))
    graph.add_edge(0, 1, bond_order=1.0)
    graph.graph["diagnostic_callback"] = lambda: None
    graph.nodes[0]["diagnostic_callback"] = lambda: None
    graph.edges[next(iter(graph.edges))]["diagnostic_callback"] = lambda: None
    lattice, origin = np.eye(3) * 6, np.array([0.1, 0.2, 0.3])
    cfg = RenderConfig(
        auto_orient=True,
        canvas_size=128,
        cell_data=CellData(lattice=lattice.copy(), cell_origin=origin.copy()),
        show_cell=False,
    )
    out = tmp_path / f"{motion}.gif"
    if motion == "rotation":
        render_rotation_gif(graph, cfg, str(out), n_frames=4, fps=5)
    else:
        render_diffuse_gif(graph, cfg, str(out), n_frames=4, fps=5, noise=0, reverse=False)
    # The input bond is vertical; the actual first rendered frame must be horizontal after PCA.
    with Image.open(out) as image:
        foreground = np.any(np.asarray(image.convert("RGB")) < 200, axis=2)
    y, x = np.where(foreground)
    assert np.ptp(x) > 2 * np.ptp(y)
    assert [graph.nodes[node]["position"] for node in graph] == [(0.0, -2.0, 0.0), (0.0, 2.0, 0.0)]
    assert "lattice" not in graph.graph
    assert cfg.cell_data is not None
    np.testing.assert_array_equal(cfg.cell_data.lattice, lattice)
    np.testing.assert_array_equal(cfg.cell_data.cell_origin, origin)
    assert cfg.auto_orient is True


# ---------------------------------------------------------------------------
# trj_bonds — per-frame bond detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recenter", [False, True])
def test_transform_frames_preserves_extra_keys(recenter):
    """View policy preserves source identity, companions and known pose."""
    from xyzrender.gif import _transform_frames
    from xyzrender.utils import RigidTransform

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
    from unittest.mock import Mock

    import graphrc

    from xyzrender import gif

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
    from xyzrender.gif import _scale_vibration_frames

    frames = [
        {"symbols": ["H"], "positions": [[1.0, 2.0, 3.0]]},
        {"symbols": ["H"], "positions": [[1.2, 1.5, 4.0]]},
    ]

    scaled = _scale_vibration_frames(frames, 2.0)

    assert scaled[0]["positions"] == [[1.0, 2.0, 3.0]]
    assert np.allclose(scaled[1]["positions"], [[1.4, 1.0, 5.0]])
    assert frames[1]["positions"] == [[1.2, 1.5, 4.0]]


def test_normal_mode_normalization_uses_active_atom_rms():
    from xyzrender.gif import _normal_mode_normalization_scale, _scale_vibration_frames

    frames = [
        {"positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]},
        {"positions": [[0.1, 0.0, 0.0], [1.2, 0.0, 0.0], [2.001, 0.0, 0.0]]},
    ]

    scale = _normal_mode_normalization_scale(frames)
    scaled = _scale_vibration_frames(frames, scale)
    displacement = np.asarray(scaled[1]["positions"]) - np.asarray(scaled[0]["positions"])
    active_rms = np.sqrt(np.mean(np.square(np.linalg.norm(displacement[:2], axis=1))))

    assert active_rms == pytest.approx(0.25)
    assert displacement[0, 0] / displacement[1, 0] == pytest.approx(0.5)


def test_normal_mode_normalization_handles_zero_displacement():
    from xyzrender.gif import _normal_mode_normalization_scale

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
    import networkx as nx

    from xyzrender.gif import _limit_normal_mode_scale

    graph = nx.Graph()
    graph.add_edge(0, 1)
    frames = [
        {"positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]},
        {"positions": [[0.0, 0.0, 0.0], displaced_position]},
    ]

    safe_scale = _limit_normal_mode_scale(frames, graph, requested_scale=2.0)

    assert safe_scale == pytest.approx(expected_scale)


def test_format_vibrational_frequency_preserves_sign():
    from xyzrender.gif import _format_vibrational_frequency

    assert _format_vibrational_frequency(1234.567) == "\u03bd\u0303 = 1234.6 cm⁻¹"
    assert _format_vibrational_frequency(-748.483) == "\u03bd\u0303 = -748.5 cm⁻¹"


def test_render_gif_normal_mode_selection_and_scale(tmp_path, normal_mode_render):
    from xyzrender import render_gif

    source, _trajectory, mock_load, mock_render = normal_mode_render
    render_gif(
        source,
        gif_vib=1,
        vib_scale=2.0,
        orient=False,
        output=tmp_path / "mode.gif",
    )

    assert mock_load.call_args.kwargs["mode"] == 1
    assert mock_load.call_args.kwargs["save_to_disk"] is False
    graph, rendered_frames, config = mock_render.call_args.args
    assert np.allclose(rendered_frames[1]["positions"], [[0.5, 0.0, 0.0], [0.9, 0.0, 0.0]])
    assert not any(data.get("TS") for _i, _j, data in graph.edges(data=True))
    assert config.ts_bonds == []


def test_render_gif_normal_mode_frequency_label(tmp_path, normal_mode_render):
    from xyzrender import render_gif
    from xyzrender.types import RenderConfig

    source, _trajectory, _mock_load, mock_render = normal_mode_render
    config = RenderConfig(padding=10)
    render_gif(
        source,
        gif_vib=1,
        config=config,
        vib_label=True,
        orient=False,
        output=tmp_path / "mode.gif",
    )

    assert mock_render.call_args.kwargs["frame_label"] == "\u03bd\u0303 = 1234.6 cm⁻¹"

    assert mock_render.call_args.args[2].padding == config.padding == 10


def test_render_gif_normal_mode_rejects_imaginary_frequency(tmp_path, normal_mode_render):
    from xyzrender import render_gif

    source, trajectory, _mock_load, mock_render = normal_mode_render
    trajectory["frequencies"] = [-748.483]
    with pytest.raises(ValueError, match=r"gif_vib=0.*imaginary frequency.*gif_ts=True explicitly"):
        render_gif(
            source,
            gif_vib=0,
            orient=False,
            output=tmp_path / "imaginary.gif",
        )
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
    from xyzrender import render_gif

    source, _trajectory, _mock_load, mock_render = normal_mode_render
    render_gif(source, gif_vib=0, config=config, no_hy=no_hy, output=tmp_path / "mode.gif")

    assert mock_render.call_args.args[2].hide_h is hidden


@pytest.mark.parametrize(
    ("ts_bonds", "auto_detect", "expected"),
    [(None, True, []), ([], False, []), ([(1, 3)], False, [(0, 2)])],
)
def test_render_gif_ts_detection_mode(tmp_path, ts_bonds, auto_detect, expected):
    from unittest.mock import patch

    import networkx as nx

    from xyzrender import render_gif

    frames = [{"symbols": ["C", "C", "C"], "positions": [[0, 0, 0], [1.4, 0, 0], [2.8, 0, 0]]}]
    auto_graph = nx.Graph()
    auto_graph.add_nodes_from(
        (i, {"symbol": "C", "position": tuple(position)}) for i, position in enumerate(frames[0]["positions"])
    )
    auto_graph.add_edge(0, 1, TS=True)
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
    graph, _frames, config = mock_render.call_args.args
    assert any(data.get("TS") for _i, _j, data in graph.edges(data=True)) is auto_detect
    assert config.ts_bonds == expected


@pytest.mark.parametrize("gif_rot", [None, "z"])
def test_render_gif_normal_mode_keeps_shared_camera_center(tmp_path, normal_mode_render, gif_rot):
    """Camera centring must not turn a vibration into motion of stationary atoms."""
    from xyzrender import render_gif

    source, trajectory, _mock_load, mock_render = normal_mode_render
    trajectory["frames"] = [
        {"symbols": ["C", "C"], "positions": [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]},
        {"symbols": ["C", "C"], "positions": [[0.0, 0.0, 0.0], [1.5, 0.2, 0.1]]},
    ]
    render_gif(
        source,
        gif_vib=0,
        gif_rot=gif_rot,
        orient=True,
        vib_frames=4,
        output=tmp_path / "vib.gif",
    )

    _graph, rendered_frames, config = mock_render.call_args.args
    initial = np.asarray(rendered_frames[0]["positions"])
    displaced = np.asarray(rendered_frames[1]["positions"])
    np.testing.assert_allclose(initial.mean(axis=0), np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(displaced[0], initial[0], atol=1e-12)
    assert np.linalg.norm(displaced[1] - initial[1]) == pytest.approx(0.25)
    np.testing.assert_allclose(mock_render.call_args.kwargs["center"], [0.0, 0.0], atol=1e-12)
    assert config.auto_orient is False


@pytest.mark.parametrize("axis", [None, np.array([0.0, 1.0, 0.0])])
def test_vibration_viewport_contains_asymmetric_displacements(axis):
    import networkx as nx

    from xyzrender.config import bind_appearance
    from xyzrender.renderer import animation_viewport, drawing_scene, scene_bounds
    from xyzrender.types import RenderConfig

    frames = [
        {"symbols": ["C", "C"], "positions": [[0, 0, 0], [0, 1, 0]]},
        {"symbols": ["C", "C"], "positions": [[0, 0, 0], [0, 3, 0]]},
    ]
    center = np.asarray(frames[0]["positions"]).mean(axis=0)
    bounds = []
    for frame in frames:
        graph = nx.Graph()
        graph.add_nodes_from((i, {"symbol": "C", "position": point}) for i, point in enumerate(frame["positions"]))
        cfg = RenderConfig()
        scene = drawing_scene(graph, cfg, bind_appearance(graph, cfg))
        bounds.append(scene_bounds(scene, rotation_axis=axis, rotation_center=center))
    span, fitted_center = animation_viewport(bounds, tuple(center[:2]))
    np.testing.assert_allclose(fitted_center, [0, 0.5])
    assert span > 5.0  # furthest atom is 2.5 Å from the fixed centre


@pytest.mark.parametrize("normal_mode", [False, True])
def test_vibration_dispatch_preserves_loaded_electronic_state(tmp_path, monkeypatch, normal_mode):
    from unittest.mock import Mock

    from xyzrender import load, render_gif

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


@pytest.mark.parametrize(
    ("mode", "auto_detect_ts", "manual_bonds", "analyse"),
    [
        (None, None, [], True),
        (None, None, [(0, 1)], False),
        (0, True, [], True),
        (None, False, [], False),
    ],
)
def test_raw_vibration_ts_analysis_policy(tmp_path, mode, auto_detect_ts, manual_bonds, analyse):
    from unittest.mock import patch

    from xyzrender.gif import render_vibration_gif

    with patch("xyzrender.readers.load_vibration_source") as load, patch("xyzrender.gif._render_vibration_gif"):
        render_vibration_gif(
            "mode.out",
            RenderConfig(ts_bonds=manual_bonds),
            str(tmp_path / "mode.gif"),
            gif_vib=mode,
            auto_detect_ts=auto_detect_ts,
        )
    assert load.call_args.kwargs["analyse"] is analyse


def test_diffusion_keeps_atom_rows_and_anchors_independent_of_source_insertion_order(tmp_path):
    from unittest.mock import patch

    import networkx as nx

    from xyzrender import Molecule, render_gif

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
    from unittest.mock import patch

    import networkx as nx
    from xyzgraph.nci import NCIData

    from xyzrender import load, render_gif
    from xyzrender.gif import _frame_config

    frames = [{"symbols": ["C", "C", "C"], "positions": [[0, 0, 0], [1.4, 0, 0], [2.8, 0, 0]]}]
    ts_graph = nx.Graph()
    ts_graph.add_nodes_from(
        (i, {"symbol": "C", "position": tuple(np.array(position) + 10)})
        for i, position in enumerate(frames[0]["positions"])
    )
    ts_graph.graph.update(lattice=np.diag([8.0, 9.0, 10.0]), lattice_origin=np.array([1.0, 2.0, 3.0]))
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
        render_gif(
            mol,
            gif_ts=True,
            orient=False,
            output=tmp_path / "ts.gif",
        )

    fixed_ncis = mock_render.call_args.kwargs["fixed_ncis"]
    assert [nci.type for nci in fixed_ncis] == ["hbond"]
    graph, rendered_frames, config = mock_render.call_args.args
    frame_config = _frame_config(graph, rendered_frames[0], config)
    assert frame_config.cell_data is not None
    np.testing.assert_allclose(frame_config.cell_data.lattice, np.diag([8.0, 9.0, 10.0]))
    np.testing.assert_allclose(frame_config.cell_data.cell_origin, [1.0, 2.0, 3.0])


@pytest.mark.parametrize("ts_bonds", [[(1, 1)], [(1, 999)]])
def test_render_gif_ts_rejects_invalid_manual_bonds(tmp_path, ts_bonds):
    from unittest.mock import patch

    from xyzrender import render_gif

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
    ],
)
def test_render_gif_rejects_invalid_options(tmp_path, monkeypatch, kwargs, match):
    from unittest.mock import Mock

    from xyzrender import load, render_gif
    from xyzrender.gif import render_vibration_gif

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
        with pytest.raises(ValueError, match=match):
            render_vibration_gif(
                "unused.xyz", RenderConfig(), str(tmp_path / "raw.gif"), vib_frames=kwargs["vib_frames"]
            )
    unread.assert_not_called()


def test_render_trajectory_gif_trj_bonds(tmp_path):
    """trj_bonds=True must rebuild graphs per frame, and those graphs must
    survive the orient/rotate transforms and reach the worker."""
    from unittest.mock import patch

    from xyzrender.gif import render_trajectory_gif
    from xyzrender.readers import load_trajectory_frames
    from xyzrender.types import RenderConfig

    frames = load_trajectory_frames(STRUCTURES / "sn2.v000.xyz")
    captured: dict = {}

    def _spy(graph, frames, config, **_):
        captured["frames"] = frames
        return [b""] * len(frames)

    with (
        patch("xyzrender.gif._render_frames", side_effect=_spy),
        patch("xyzrender.gif._stitch_gif"),
    ):
        render_trajectory_gif(frames=frames, config=RenderConfig(), output=str(tmp_path / "x.gif"), trj_bonds=True)

    seen = captured["frames"]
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
    from xyzrender import render_gif

    trajectory = tmp_path / "variable.xyz"
    trajectory.write_text(_VARIABLE_ATOM_XYZ)

    message = (
        "Trajectory has non-uniform atom counts: first frame has 2 atoms, "
        "frame 1 has 3. If this is intentional, use --var-atoms"
    )
    with pytest.raises(ValueError, match=re.escape(message)) as exc_info:
        render_gif(trajectory, gif_trj=True, output=tmp_path / "variable.gif")
    assert str(exc_info.value) == message


def test_render_gif_variable_atoms_opt_in_reaches_public_renderer(tmp_path):
    """var_atoms=True renders every independently sized frame through the public API."""
    from unittest.mock import patch

    from xyzrender import render_gif

    trajectory = tmp_path / "variable.xyz"
    trajectory.write_text(_VARIABLE_ATOM_XYZ)
    captured: dict = {}

    def _spy(graph, frames, config, **_):
        captured["frames"] = frames
        return [b""] * len(frames)

    with (
        patch("xyzrender.gif._render_frames", side_effect=_spy),
        patch("xyzrender.gif._stitch_gif"),
    ):
        render_gif(
            trajectory,
            gif_trj=True,
            var_atoms=True,
            orient=False,
            output=tmp_path / "variable.gif",
        )

    assert [len(frame["symbols"]) for frame in captured["frames"]] == [2, 3, 2, 2]
    assert all("graph" in frame for frame in captured["frames"])


def test_render_trajectory_gif_auto_enables_trj_bonds_for_variable_atoms(tmp_path):
    """Differing atom counts must trigger per-frame graphs even if trj_bonds=False."""
    from unittest.mock import patch

    from xyzrender.gif import render_trajectory_gif
    from xyzrender.types import RenderConfig

    captured: dict = {}

    def _spy(graph, frames, config, **_):
        captured["frames"] = frames
        return [b""] * len(frames)

    with (
        patch("xyzrender.gif._render_frames", side_effect=_spy),
        patch("xyzrender.gif._stitch_gif"),
    ):
        render_trajectory_gif(
            frames=[dict(f) for f in _VARIABLE_ATOM_FRAMES],
            config=RenderConfig(),
            output=str(tmp_path / "x.gif"),
            trj_bonds=False,
        )

    seen = captured["frames"]
    assert all("graph" in f for f in seen), "variable atom counts must trigger per-frame graphs"
    assert [g.number_of_nodes() for g in (f["graph"] for f in seen)] == [2, 3]


def test_render_trajectory_gif_orients_from_matching_reference_frame(tmp_path):
    """Reference orientation must not align a differently sized final frame."""
    from unittest.mock import patch

    import networkx as nx

    from xyzrender.gif import render_trajectory_gif
    from xyzrender.types import RenderConfig

    frames = [
        {
            "symbols": ["C", "N", "O"],
            "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        },
        {
            "symbols": ["C", "N", "O", "H"],
            "positions": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]],
        },
    ]
    reference = nx.Graph()
    for i, (symbol, position) in enumerate(
        zip(frames[0]["symbols"], [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], strict=True)
    ):
        reference.add_node(i, symbol=symbol, position=position)

    captured: dict = {}

    def _spy(graph, rendered_frames, config, **_):
        captured["frames"] = rendered_frames
        return [b""] * len(rendered_frames)

    with (
        patch("xyzrender.gif._render_frames", side_effect=_spy),
        patch("xyzrender.gif._stitch_gif"),
    ):
        render_trajectory_gif(
            frames=frames,
            config=RenderConfig(auto_orient=False),
            output=str(tmp_path / "oriented.gif"),
            reference_graph=reference,
        )

    assert [len(frame["positions"]) for frame in captured["frames"]] == [3, 4]
    np.testing.assert_allclose(
        captured["frames"][0]["positions"],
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
    from unittest.mock import Mock, patch

    import networkx as nx
    from xyzgraph.nci import NCIData

    from xyzrender.gif import _render_traj_frame
    from xyzrender.types import RenderConfig

    graph = nx.Graph()
    graph.add_nodes_from(
        [
            (0, {"symbol": "C", "position": (0.0, 0.0, 0.0)}),
            (1, {"symbol": "C", "position": (1.4, 0.0, 0.0)}),
        ]
    )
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
    from unittest.mock import patch

    from xyzrender import render_gif

    with patch("xyzrender.gif._render_rotation_gif") as mock_render:
        render_gif(_tiny_molecule(), gif_rot=True, output=tmp_path / "true.gif")

    assert mock_render.call_args.kwargs["axis"] == "y"


@pytest.mark.parametrize("preloaded", [False, True])
def test_render_gif_rotation_filters_detected_nci_types(tmp_path, preloaded):
    from unittest.mock import patch

    from xyzrender import load, render_gif

    path = STRUCTURES / "bimp.v000.xyz"
    molecule = load(path) if preloaded else None
    source = molecule if molecule is not None else path
    with patch("xyzrender.gif._render_rotation_gif") as mock_render:
        render_gif(source, gif_rot="y", detect_nci=["hb"], output=tmp_path / "nci.gif")

    graph = mock_render.call_args.args[0].model.graph
    nci_types = {data["nci_type"] for *_edge, data in graph.edges(data=True) if data.get("NCI")}
    assert nci_types == {"hbond_bifurcated"}
    if molecule is not None:
        assert not any(data.get("NCI") for *_edge, data in molecule.graph.edges(data=True))


def test_render_gif_rotation_detects_ncis_after_atom_filtering(tmp_path):
    from unittest.mock import patch

    from xyzrender import render_gif

    with patch("xyzrender.gif._render_rotation_gif") as mock_render:
        render_gif(
            STRUCTURES / "bimp.v000.xyz",
            gif_rot="y",
            detect_nci="pi",
            only="1-172",
            output=tmp_path / "nci.gif",
        )

    graph = mock_render.call_args.args[0].model.graph
    assert any(data.get("NCI") for *_edge, data in graph.edges(data=True))


def test_api_render_gif_bounce(tmp_path):
    pytest.importorskip("cairosvg", reason="cairosvg required")
    from xyzrender import render_gif
    from xyzrender.api import GIFResult

    out = str(tmp_path / "bounce.gif")
    result = render_gif(
        STRUCTURES / "caffeine.xyz",
        output=out,
        gif_bounce=30.0,
        rot_frames=4,
        gif_fps=5,
        orient=False,
    )
    assert isinstance(result, GIFResult)
    assert result.path.exists()
    assert result.path.stat().st_size > 0


def test_api_render_gif_bounce_axis_tuple(tmp_path):
    pytest.importorskip("cairosvg", reason="cairosvg required")
    from xyzrender import render_gif

    out = str(tmp_path / "bounce_x.gif")
    result = render_gif(
        STRUCTURES / "caffeine.xyz",
        output=out,
        gif_bounce=(30.0, "x"),
        rot_frames=4,
        gif_fps=5,
        orient=False,
    )
    assert result.path.exists()


def test_render_gif_bounce_invalid(tmp_path):
    from xyzrender import render_gif

    with pytest.raises(ValueError, match="gif_bounce must be > 0"):
        render_gif(
            STRUCTURES / "caffeine.xyz",
            output=str(tmp_path / "x.gif"),
            gif_bounce=0.0,
        )

    with pytest.raises(ValueError, match="gif_bounce must be > 0"):
        render_gif(
            STRUCTURES / "caffeine.xyz",
            output=str(tmp_path / "x.gif"),
            gif_bounce=-10.0,
        )


def test_render_gif_bounce_gif_rot_conflict(tmp_path):
    from xyzrender import render_gif

    with pytest.raises(ValueError, match="gif_bounce and gif_rot are mutually exclusive"):
        render_gif(
            STRUCTURES / "caffeine.xyz",
            output=str(tmp_path / "x.gif"),
            gif_bounce=(30.0, "x"),
            gif_rot="y",
        )


def test_render_gif_bounce_invalid_axis(tmp_path):
    from xyzrender import render_gif

    with pytest.raises(ValueError, match="invalid gif_bounce axis"):
        render_gif(
            STRUCTURES / "caffeine.xyz",
            output=str(tmp_path / "x.gif"),
            gif_bounce=(30.0, "qq"),
        )


def test_gifresult_save(tmp_path):
    pytest.importorskip("cairosvg", reason="cairosvg required")
    from xyzrender import render_gif
    from xyzrender.api import GIFResult

    src = str(tmp_path / "src.gif")
    result = render_gif(
        STRUCTURES / "caffeine.xyz",
        output=src,
        gif_rot="y",
        rot_frames=4,
        gif_fps=5,
        orient=False,
    )
    assert isinstance(result, GIFResult)
    assert result.path.exists()
    dest = tmp_path / "copy.gif"
    result.save(dest)
    assert dest.exists()
    assert dest.read_bytes() == Path(src).read_bytes()


# ---------------------------------------------------------------------------
# render_gif — style binding and configuration ownership before dispatch
# ---------------------------------------------------------------------------


def _tiny_molecule():
    import networkx as nx

    from xyzrender.api import Molecule

    g = nx.Graph()
    g.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    g.add_node(1, symbol="H", position=(1.0, 0.0, 0.0))
    g.add_edge(0, 1, bond_order=1.0)
    return Molecule(graph=g)


def _capture_rotation_cfg():
    """Patch render_rotation_gif and return (context-manager, captured-dict)."""
    from unittest.mock import patch

    captured: dict = {}

    def _spy(scene, output=None, **_):
        captured["scene"] = scene
        captured["cfg"] = scene.config

    return patch("xyzrender.gif._render_rotation_gif", side_effect=_spy), captured


@pytest.mark.parametrize("bands", [2, 3])
def test_banded_hydrogens_remain_shaded_with_existing_gif_encoder(tmp_path, bands):
    import networkx as nx
    from PIL import Image

    from xyzrender import build_config, render_gif
    from xyzrender.api import Molecule

    graph = nx.Graph()
    graph.add_node(0, symbol="H", position=(-0.4, 0.0, 0.0))
    graph.add_node(1, symbol="H", position=(0.4, 0.0, 0.0))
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
    from xyzrender.api import render_gif
    from xyzrender.colors import resolve_color
    from xyzrender.types import OverlayConfig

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


@pytest.mark.parametrize("flat", [None, False, True])
def test_render_gif_rot_applies_surface_overrides(tmp_path, flat):
    """Resolve actual MO parameters and commit flat shading before frame dispatch."""
    from unittest.mock import patch

    from xyzrender.api import render_gif
    from xyzrender.cube import CubeData

    mol = _tiny_molecule()
    mol.cube_data = CubeData(
        atoms=[(data["symbol"], data["position"]) for _, data in mol.graph.nodes(data=True)],
        origin=np.zeros(3),
        steps=np.eye(3),
        grid_shape=(2, 2, 2),
        grid_data=np.zeros((2, 2, 2)),
        mo_index=None,
    )
    with patch("xyzrender.gif._render_rotation_gif") as worker:
        render_gif(
            mol,
            gif_rot="y",
            config={"flat_mo": True, "surface_opacity": 0.37},
            mo=True,
            mo_pos_color="cyan",
            mo_neg_color="magenta",
            mo_upsample=2,
            flat_mo=flat,
            dens_color="grey",
            output=str(tmp_path / "x.gif"),
        )
    (binding,) = worker.call_args.kwargs["surfaces"]
    assert binding.cube is mol.cube_data
    assert binding.params.pos_color == "cyan"
    assert binding.params.neg_color == "magenta"
    assert binding.params.upsample_factor == 2
    assert binding.params.flat is (flat is not False)
    assert worker.call_args.args[0].config.flat_mo is (flat is not False)
    assert worker.call_args.args[0].config.surface_opacity == 0.37


@pytest.mark.parametrize("surface", ["mo", "dens"])
@pytest.mark.parametrize("animated", [False, True])
def test_surface_requires_volume(surface, animated, tmp_path):
    from functools import partial

    from xyzrender import render, render_gif

    renderer = partial(render_gif, gif_rot="y", output=tmp_path / "x.gif") if animated else render
    with pytest.raises(ValueError, match=f"{surface}=True requires a .cube"):
        renderer(_tiny_molecule(), mo=surface == "mo", dens=surface == "dens")


@pytest.mark.parametrize("overlay", [False, True])
def test_render_gif_rotation_owns_config_overrides(tmp_path, overlay):
    """Static-style overrides and ownership survive ordinary and overlay rotations."""
    from unittest.mock import patch

    from xyzrender.api import render_gif
    from xyzrender.types import RenderConfig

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
    from unittest.mock import patch

    from xyzrender import gif, readers, render_gif
    from xyzrender.types import CellData, RenderConfig

    source = tmp_path / "charged.xyz"
    source.write_text("1\ncharge=-1 multiplicity=1\nCl 0 0 0\n" * 2)
    config = (
        RenderConfig(cell_data=CellData(lattice=np.array([[0.0, 2.0, 0.0], [-3.0, 1.0, 0.0], [0.0, 0.0, 4.0]])))
        if renderer == "_render_diffuse_gif"
        else "default"
    )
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
        render_gif(source, **mode, config=config, output=tmp_path / "path.gif")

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
    from xyzrender.api import render_gif
    from xyzrender.renderer import animation_viewport, drawing_scene, scene_bounds
    from xyzrender.types import ATOM_APPEARANCE, RenderConfig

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
    from dataclasses import replace
    from unittest.mock import patch

    from xyzrender import gif, load, render_gif
    from xyzrender.nci_filter import NCI_GROUPS, resolve_nci_types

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
    from xyzrender import api, gif

    source = tmp_path / "cell.xyz"
    source.write_text('2\nLattice="5 0 0 0 5 0 0 0 5" charge=0 multiplicity=1\nH 0 0 0\nH 0.74 0 0\n')
    mol = api.load(source)
    assert mol.cell_data is not None
    captured = {}

    def render(scene, **kwargs):
        captured.update(graph=scene.model.graph, config=scene.config)
        scene.model.graph.nodes[0]["position"] = (9.0, 9.0, 9.0)
        scene.config.cell_data.lattice[:] = 9.0

    monkeypatch.setattr(gif, "_render_rotation_gif", render)
    monkeypatch.setattr(api, "load", lambda _, **_options: mol)
    api.render_gif(source if from_path else mol, gif_rot=True, ghosts=False, output=tmp_path / "path.gif")

    assert captured["graph"] is not mol.graph
    assert captured["config"].cell_data is not mol.cell_data
    assert captured["config"].show_cell
    np.testing.assert_array_equal(mol.graph.nodes[0]["position"], (0.0, 0.0, 0.0))
    np.testing.assert_array_equal(mol.cell_data.lattice, np.eye(3) * 5)


@pytest.mark.parametrize("orientation", ["none", "pca", "reference"])
@pytest.mark.parametrize("axis", [None, "z"])
def test_normal_mode_transforms_preserve_stationary_atom(monkeypatch, tmp_path, orientation, axis):
    """Exercise frame workers: camera transforms must preserve a mode's fixed pivot."""
    from unittest.mock import patch

    import networkx as nx

    from xyzrender.gif import render_vibration_gif
    from xyzrender.types import RenderConfig

    equilibrium = np.array([[2.0, 3.0, 0.0], [3.4, 3.0, 0.0], [2.0, 4.4, 0.0]])
    frames = []
    for displacement in [0.0, 0.1, 0.0, -0.1]:
        positions = equilibrium.copy()
        positions[1] += [displacement, 2 * displacement, displacement]
        frames.append({"symbols": ["C", "C", "C"], "positions": positions.tolist()})
    reference = None
    if orientation == "reference":
        reference = nx.Graph()
        rotated = equilibrium[:, [1, 0, 2]] * [-1, 1, 1]
        for i, position in enumerate(rotated):
            reference.add_node(i, symbol="C", position=tuple(position))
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
        render_vibration_gif(
            "mode.out",
            RenderConfig(auto_orient=orientation != "none"),
            str(tmp_path / "mode.gif"),
            gif_vib=0,
            reference_graph=reference,
            axis=axis,
            n_frames=4 if axis else None,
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
    from unittest.mock import patch

    import networkx as nx

    from xyzrender import render_gif

    frame = {"symbols": ["C", "C", "C"], "positions": [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 1.4, 0.2]]}
    source = _mode_source(tmp_path, frame)
    graph = nx.Graph()
    graph.add_nodes_from((i, {"symbol": "C", "position": tuple(p)}) for i, p in enumerate(frame["positions"]))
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
    from itertools import product

    import networkx as nx

    from xyzrender.config import bind_appearance
    from xyzrender.gif import _axis_angle_matrix, _frame_center, _rotation_axis
    from xyzrender.renderer import animation_viewport, drawing_scene, fit_scene, scene_bounds
    from xyzrender.types import CellData, RenderConfig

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
    center = _frame_center(frames, RenderConfig(cell_data=cell), rotation_axis=axis, reference_frame=reference)
    np.testing.assert_allclose(center, expected_center[:2])
    bounds = []
    for frame in frames:
        graph = nx.Graph()
        graph.add_nodes_from((i, {"symbol": "C", "position": p}) for i, p in enumerate(frame["positions"]))
        cfg = RenderConfig(cell_data=cell)
        scene = drawing_scene(graph, cfg, bind_appearance(graph, cfg))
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
    import pickle
    from unittest.mock import patch

    import networkx as nx

    from xyzrender.gif import _render_traj_frame
    from xyzrender.renderer import drawing_scene
    from xyzrender.types import CellData, RenderConfig, VectorArrow

    positions = [[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
    graph = nx.Graph()
    # Source diagnostics stay upstream of the serialized drawing graph.
    graph.graph["diagnostic_callback"] = lambda: None
    graph.add_nodes_from((i, {"symbol": "C", "position": tuple(p)}) for i, p in enumerate(positions))
    vector = VectorArrow(origin=np.array([4.0, 0.0, 0.0]), vector=np.array([1.0, 0.0, 0.0]))
    cell = CellData(lattice=np.array([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 4.0]]))
    cfg = RenderConfig(vectors=[vector], pore_centroids=[(4.0, 2.0, 0.0)], cell_data=cell)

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
    np.testing.assert_allclose(scene.config.pore_centroids, [[1, 1, 0]], atol=1e-12)
    np.testing.assert_allclose(scene.config.cell_data.lattice, [[0, 2, 0], [-3, 1, 0], [0, 0, 4]], atol=1e-12)
    np.testing.assert_allclose(scene.config.cell_data.cell_origin, [3, -3, 0], atol=1e-12)
    assert scene.config.vectors[0] is not vector
    np.testing.assert_array_equal(vector.origin, [4, 0, 0])
    np.testing.assert_array_equal(vector.vector, [1, 0, 0])
    np.testing.assert_array_equal(cell.cell_origin, [0, 0, 0])
    assert cfg.pore_centroids == [(4.0, 2.0, 0.0)]


@pytest.mark.parametrize(("width", "background"), [(240, None), (800, "#ffffff")])
def test_frequency_label_header_preserves_entire_wide_frame(width, background):
    from io import BytesIO

    from PIL import Image, ImageDraw

    from xyzrender.gif import _add_png_label
    from xyzrender.types import RenderConfig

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


def test_missing_bond_maps_render_in_rotation_and_rebuilt_trajectory_frames(tmp_path, monkeypatch):
    from io import BytesIO
    from xml.etree import ElementTree as ET

    import numpy as np
    from PIL import Image

    from xyzrender import gif, load, render_gif
    from xyzrender.cmap import bond_color_hex
    from xyzrender.types import RenderConfig

    svgs = []
    original_render = gif._paint_svg

    def record_svg(*args, **kwargs):
        svg = original_render(*args, **kwargs)
        svgs.append(svg)
        return svg

    monkeypatch.setattr(gif, "_paint_svg", record_svg)
    monkeypatch.setattr(gif, "_collect_jobs", _serial_jobs)
    path = tmp_path / "separated.xyz"
    frame = "3\nseparated\nH 0 6 0\nC -2 0 0\nO 2 0 0\n"
    path.write_text(frame * 2)
    cmap_file = tmp_path / "pairs.txt"
    cmap_file.write_text("2 3 1\n")
    config = RenderConfig(
        canvas_size=320, cmap_range=(0, 1), cmap_palette="viridis", fog=False, gradient=False, auto_orient=False
    )
    mol = load(path)
    for name in ("rotation", "trajectory"):
        svgs.clear()
        output = tmp_path / f"{name}.gif"
        if name == "rotation":
            render_gif(mol, config=config, gif_rot="z", rot_frames=2, only="2,3", bond_cmap=cmap_file, output=output)
        else:
            config.bond_cmap = {(1, 2): 1.0}
            render_gif(path, config=config, gif_trj=True, trj_bonds=True, detect_nci=True, output=output)
        assert len(svgs) == 2
        expected = bond_color_hex(1, "viridis", 0, 1)
        for svg in svgs:
            root = ET.fromstring(svg)
            assert any(el.get("stroke") == expected and "stroke-dasharray" in el.attrib for el in root.iter())
        image = Image.open(BytesIO(output.read_bytes())).convert("RGB")
        r, g, b = tuple(int(expected[i : i + 2], 16) for i in (1, 3, 5))
        pixels = np.asarray(image, dtype=int)
        assert np.abs(pixels - (r, g, b)).sum(axis=2).min() < 60
    assert not mol.graph.edges


@pytest.mark.parametrize("mode", ["trajectory", "manual_ts"])
def test_dynamic_global_bond_requests_render_without_changing_source(tmp_path, monkeypatch, mode):
    from xml.etree import ElementTree as ET

    import networkx as nx

    from xyzrender import gif, load, render_gif

    path = tmp_path / "water-helium.xyz"
    path.write_text("4\nwater and helium\nO 0 0 0\nH .96 0 0\nH -.24 .93 0\nHe .96 3.5 0\n" * 2)
    mol = load(path, trajectory=mode == "trajectory", vibration_mode=0 if mode == "manual_ts" else None)
    assert set(mol.graph.edges) == {(0, 1), (0, 2)}
    before = mol.copy()
    sources = mol._trajectory_sources if mol._vibration is None else mol._vibration.sources
    source_atoms = copy.deepcopy([source.data.atoms for source in sources])
    svgs = []
    paint = gif._paint_svg

    def capture(scene, **kwargs):
        svg = paint(scene, **kwargs)
        svgs.append(svg)
        return svg

    monkeypatch.setattr(gif, "_paint_svg", capture)
    monkeypatch.setattr(gif, "_collect_jobs", _serial_jobs)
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

    assert len(svgs) == 2
    for svg in svgs:
        lines = [element for element in ET.fromstring(svg).iter() if element.tag.endswith("}line")]
        assert any(line.get("x1") == line.get("x2") for line in lines), svg  # new vertical H-He bond
        assert not any(line.get("y1") == line.get("y2") for line in lines)  # removed horizontal O-H bond
    assert nx.utils.graphs_equal(mol.graph, before.graph)
    assert [source.data.atoms for source in sources] == source_atoms


@pytest.mark.parametrize("bond_map", [{(0, 1): 0.5}, {}])
def test_render_gif_rejects_conflicting_maps_without_writing_output(tmp_path, bond_map):
    from pathlib import Path

    from xyzrender import load, render_gif
    from xyzrender.types import RenderConfig

    mol = load(Path(__file__).resolve().parent.parent / "examples/structures/ethanol.xyz")
    output = tmp_path / "conflicting.gif"
    with pytest.raises(ValueError, match="Atom and bond colormaps are mutually exclusive"):
        render_gif(mol, config=RenderConfig(atom_cmap={0: 0.2}), bond_cmap=bond_map, gif_rot="y", output=output)
    assert not output.exists()


def test_add_png_label_transparent_and_none_background():
    pytest.importorskip("cairosvg", reason="cairosvg required")
    from io import BytesIO

    from PIL import Image

    from xyzrender.gif import _add_png_label, _render_label_header
    from xyzrender.types import RenderConfig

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


def test_render_gif_temp_output_closes_fd(monkeypatch):
    import os
    import tempfile

    from xyzrender import gif, load, render_gif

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

    mol = load(STRUCTURES / "ethanol.xyz")
    mol._input = None  # force temp-path branch
    result = render_gif(mol, gif_rot="y", orient=False)
    try:
        assert len(created_fds) == 1
        assert created_fds[0] in closed
    finally:
        result.path.unlink(missing_ok=True)


def test_diffuse_frames_anchor_pinning_bonds_and_reverse():
    import networkx as nx
    import numpy as np

    from xyzrender.diffuse import diffuse_frames, parse_anchor

    assert parse_anchor(None) is None
    assert parse_anchor("1-3,5") == {0, 1, 2, 4}
    assert parse_anchor([1, 4]) == {0, 3}

    g = nx.Graph()
    # Include an atom exactly at the centroid (0, 0, 0) to exercise the at_center branch
    g.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
    g.add_node(1, symbol="H", position=(1.0, 0.0, 0.0))
    g.add_node(2, symbol="H", position=(-1.0, 0.0, 0.0))
    g.add_edges_from([(0, 1), (0, 2)])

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
