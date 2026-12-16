"""Tests for CLI helpers and dispatch validation."""

import io
import json
import logging
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import xyzgraph

from tests.conftest import STRUCTURES
from xyzrender import api, load, readers, render
from xyzrender.cli import _basename, _parse_pairs, main
from xyzrender.cmap import bond_color_hex
from xyzrender.config import build_config

_ROOT = Path(__file__).resolve().parent.parent
_CAFFEINE = STRUCTURES / "caffeine.xyz"
_CLI_ENV = os.environ.copy()
_CLI_ENV["PYTHONPATH"] = str(_ROOT / "src") + (
    os.pathsep + _CLI_ENV["PYTHONPATH"] if _CLI_ENV.get("PYTHONPATH") else ""
)


@pytest.mark.parametrize(
    ("name", "from_stdin", "expected"),
    [
        ("molecule.xyz", False, "molecule"),
        ("/path/to/caffeine.xyz", False, "caffeine"),
        ("calc.out", False, "calc"),
        (None, True, "graphic"),
        ("molecule.xyz", True, "graphic"),
        (None, False, "graphic"),
    ],
)
def test_basename(name, from_stdin, expected):
    assert _basename(name, from_stdin=from_stdin) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1-6", [(0, 5)]),
        ("1-6,3-4", [(0, 5), (2, 3)]),
        ("", []),
        ("   ", []),
    ],
)
def test_parse_pairs(raw, expected):
    assert _parse_pairs(raw) == expected


# ---------------------------------------------------------------------------
# CLI dispatch: argparse namespace validation
# ---------------------------------------------------------------------------


def _run_cli(*args: str, expect_error: bool = False, stdin: str | None = None) -> subprocess.CompletedProcess:
    """Run xyzrender CLI as a subprocess (used for entrypoint and stdin-pipe smoke tests)."""
    result = subprocess.run(
        [sys.executable, "-c", "from xyzrender.cli import main; main()", *args],
        capture_output=True,
        text=True,
        input=stdin,
        timeout=30,
        check=False,
        env=_CLI_ENV,
    )
    if expect_error:
        assert result.returncode != 0, f"Expected error but got rc=0: {result.stdout}"
    return result


def _write_var_atoms_traj(tmp_path: Path) -> Path:
    trajectory = tmp_path / "variable.xyz"
    trajectory.write_text("2\nframe 0\nH 0 0 0\nH 0 0 0.7\n3\nframe 1\nH 0 0 0\nH 0 0 0.8\nH 0 0 1.6\n")
    return trajectory


@pytest.fixture
def cli_run(monkeypatch, capsys):
    """Run xyzrender.cli.main() in-process without subprocess startup overhead."""

    class _TtyStringIO(io.StringIO):
        def isatty(self) -> bool:
            return True

    def _run(*args: str, expect_error: bool = False) -> SimpleNamespace:
        pkg_logger = logging.getLogger("xyzrender")
        saved_handlers = list(pkg_logger.handlers)
        saved_level = pkg_logger.level
        pkg_logger.handlers.clear()
        monkeypatch.setattr(sys, "argv", ["xyzrender", *args])
        monkeypatch.setattr(sys, "stdin", _TtyStringIO(""))
        rc = 0
        try:
            main()
        except SystemExit as exc:
            rc = exc.code if isinstance(exc.code, int) else 1
        finally:
            pkg_logger.handlers[:] = saved_handlers
            pkg_logger.setLevel(saved_level)
        out = capsys.readouterr()
        if expect_error:
            assert rc != 0, f"Expected error but got rc=0: {out.out}"
        return SimpleNamespace(returncode=rc, stdout=out.out, stderr=out.err)

    return _run


def test_version_flag():
    result = _run_cli("--version")
    assert result.returncode == 0
    assert "xyzrender" in result.stdout


def test_compact_help(cli_run):
    result = cli_run("-h")
    assert result.returncode == 0
    assert "Run 'xyzrender --help' for full details" in result.stdout


def test_full_help(cli_run):
    result = cli_run("--help")
    assert result.returncode == 0
    # Full argparse help includes "usage:" header
    assert "usage:" in result.stdout
    assert "--nci-surf" in result.stdout
    assert "--igmh-surf" not in result.stdout


@pytest.mark.parametrize(
    ("flags", "stops"),
    [
        ((), 6),
        (("--gradient", "bands", "--gradient-bands", "2"), 4),
        (("--gradient=bands", "--gradient-bands", "4"), 8),
        (("--grad",), 3),
        (("--no-grad",), 0),
    ],
)
def test_basic_render(cli_run, tmp_path, flags, stops):
    source = tmp_path / "atom.xyz"
    source.write_text("1\ncarbon\nC 0 0 0\n")
    out = tmp_path / "test.svg"
    result = cli_run(*flags, str(source), "--config", "cartoon", "-o", str(out))
    assert result.returncode == 0
    root = ET.fromstring(out.read_text())
    gradients = root.findall(".//{*}radialGradient")
    assert len(root.findall(".//{*}circle")) == 1
    assert [len(gradient) for gradient in gradients] == ([stops] if stops else [])


def test_stdin_orientation_matches_api(tmp_path):
    text = "2\n\nN 0 0 0\nN 0 0 1.1\n"
    piped = tmp_path / "piped.svg"
    views = []
    for orient, flags in [(None, []), (False, ["--no-orient"])]:
        result = _run_cli(*flags, "--measure", "-o", str(piped), stdin=text)
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == ["Bond Distances:", "     N1 - N2     1.100Å"]
        cli = ET.fromstring(piped.read_text())
        direct = ET.fromstring(str(render(load(io.StringIO(text)), orient=orient)))
        assert cli.attrib["viewBox"] == direct.attrib["viewBox"]
        actual = [(c.attrib["cx"], c.attrib["cy"]) for c in cli.findall("{*}circle")]
        expected = [(c.attrib["cx"], c.attrib["cy"]) for c in direct.findall("{*}circle")]
        assert actual == expected
        views.append(actual)
    assert views[0] != views[1]


@pytest.mark.parametrize("rebuild", [False, True])
def test_smiles_uses_api_source_policy(cli_run, tmp_path, rebuild):
    pytest.importorskip("rdkit", reason="rdkit required")
    output = tmp_path / "water.svg"
    args = ["--smi", "O", "--no-orient", "-o", str(output)]
    if rebuild:
        args.append("--rebuild")
    with (
        patch.object(readers, "build_graph", wraps=readers.build_graph) as builder,
        patch.object(api, "render", wraps=api.render) as rendered,
    ):
        result = cli_run(*args)
    assert result.returncode == 0
    assert builder.call_count == int(rebuild)
    mol = rendered.call_args.args[0]
    assert mol._input is not None
    assert mol._input.rebuild is rebuild
    assert (mol.graph.number_of_nodes(), mol.graph.number_of_edges()) == (3, 2)
    assert "</svg>" in output.read_text()
    assert output.with_suffix(".xyz").read_text().splitlines()[:2] == ["3", "O"]


def test_no_bo_preserves_loaded_chemistry(cli_run, monkeypatch, tmp_path):
    source = tmp_path / "nitrogen.xyz"
    source.write_text("2\n\nN 0 0 0\nN 0 0 1.1\n")
    requests = []
    monkeypatch.setattr(api, "render", lambda mol, **options: requests.append((mol, options["bo"])))

    result = cli_run(str(source), "--no-bo", "--no-orient")

    assert result.returncode == 0
    mol, bo = requests[0]
    assert bo is False
    assert mol.graph.edges[0, 1]["bond_order"] == 3.0
    assert [data["valence"] for _, data in mol.graph.nodes(data=True)] == [3.0, 3.0]
    assert [data["formal_charge"] for _, data in mol.graph.nodes(data=True)] == [0, 0]


def test_nci_flag_accepts_optional_type_groups(cli_run, tmp_path):
    source = STRUCTURES / "bimp.v000.xyz"
    all_out = tmp_path / "all.svg"
    hb_out = tmp_path / "hb.svg"

    all_result = cli_run(str(source), "--nci", "--no-grad", "--no-orient", "-o", str(all_out))
    with (
        patch("xyzgraph.detect_ncis", wraps=xyzgraph.detect_ncis) as detected,
        patch("xyzrender.gif._render_rotation_gif") as animated,
    ):
        hb_result = cli_run(str(source), "--nci", "hb", "--no-grad", "--no-orient", "--gif-rot", "y", "-o", str(hb_out))

    assert all_result.returncode == 0
    assert hb_result.returncode == 0
    assert all_out.read_text().count("<circle") > hb_out.read_text().count("<circle")
    detected.assert_called_once()
    graph = animated.call_args.args[0].model.graph
    assert {data["nci_type"] for *_pair, data in graph.edges(data=True) if data.get("NCI")} == {"hbond_bifurcated"}


def test_bare_nci_flag_can_precede_input(cli_run, tmp_path):
    source = STRUCTURES / "bimp.v000.xyz"
    output = tmp_path / "nci.svg"

    result = cli_run("--nci", str(source), "--no-grad", "--no-orient", "-o", str(output))

    assert result.returncode == 0
    assert output.exists()


@pytest.mark.skipif(not (STRUCTURES / "caffeine_dens.cube").exists(), reason="fixture not found")
def test_cub_density_surface(cli_run, tmp_path):
    src = STRUCTURES / "caffeine_dens.cube"
    cub = tmp_path / "caffeine_dens.cub"
    cub.write_bytes(src.read_bytes())
    out = tmp_path / "dens.svg"

    result = cli_run(str(cub), "--dens", "--ts", "-o", str(out))

    assert result.returncode == 0
    assert out.exists()
    assert result.stderr.count("ts_detect has no effect on cube input") == 1


@pytest.mark.skipif(not (STRUCTURES / "ethanol.xyz").exists(), reason="fixture not found")
def test_cli_bond_cmap(cli_run, tmp_path):
    eth = STRUCTURES / "ethanol.xyz"
    cmap_file = tmp_path / "bond_cmap.txt"
    cmap_file.write_text("2 3 1.0\n")
    out = tmp_path / "ethanol_bond.svg"
    result = cli_run(
        str(eth),
        "--bond-cmap",
        str(cmap_file),
        "--cmap-range",
        "0",
        "1",
        "--cmap-palette",
        "coolwarm",
        "-o",
        str(out),
    )
    assert result.returncode == 0
    assert bond_color_hex(1.0, "coolwarm", 0.0, 1.0) in out.read_text()


@pytest.mark.skipif(
    not ((STRUCTURES / "caffeine_dens.cube").exists() and (STRUCTURES / "caffeine_esp.cube").exists()),
    reason="fixtures not found",
)
def test_cli_esp_uses_shared_cmap_palette(cli_run, tmp_path):
    dens = STRUCTURES / "caffeine_dens.cube"
    esp = STRUCTURES / "caffeine_esp.cube"
    out = tmp_path / "esp.svg"

    result = cli_run(str(dens), "--esp", str(esp), "--cmap-palette", "coolwarm", "--cbar", "-o", str(out))

    assert result.returncode == 0
    svg = out.read_text()
    assert "#b40426" in svg
    assert "#3b4cc0" in svg


@pytest.mark.parametrize(
    "args",
    [
        pytest.param((), id="no-input"),
        pytest.param((str(_CAFFEINE), "--gif-diffuse", "--gif-ts"), id="gif-diffuse-ts-incompatible"),
        pytest.param((str(_CAFFEINE), "--hl", "1-5", "red", "extra"), id="hl-too-many-args"),
    ],
)
def test_cli_error_exits(cli_run, args):
    result = cli_run(*args, expect_error=True)
    assert result.returncode != 0


@pytest.mark.parametrize("option", ["--overlay", "--overlay-color"])
def test_ensemble_uses_api_applicability(cli_run, tmp_path, option):
    source = tmp_path / "two-frames.xyz"
    source.write_text("2\n\nN 0 0 0\nN 0 0 1.1\n2\n\nN 0 0 0\nN 0 0 1.2\n")
    output = tmp_path / "ensemble.svg"
    value = str(source) if option == "--overlay" else "crimson"
    result = cli_run(str(source), "--ensemble", option, value, "-o", str(output))
    if option == "--overlay":
        assert result.returncode == 2
        assert "ensemble cannot be combined with overlay=" in result.stderr
        assert not output.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert output.read_text().count("<circle") == 4


def test_gif_ts_manual_bonds_skip_auto_ts_load(cli_run, tmp_path):
    source = STRUCTURES / "sn2.out"
    with (
        patch.object(api, "load", wraps=api.load) as mock_load,
        patch.object(api, "render") as mock_render,
        patch.object(api, "render_gif") as mock_gif,
    ):
        result = cli_run(
            str(source),
            "--gif-ts",
            "--ts-bond",
            "1-3",
            "-o",
            str(tmp_path / "ts.svg"),
            "-go",
            str(tmp_path / "ts.gif"),
        )

    assert result.returncode == 0
    assert mock_load.call_args_list[0].kwargs["ts_detect"] is False
    assert mock_render.call_args.kwargs["ts_bonds"] == mock_gif.call_args.kwargs["ts_bonds"] == [(1, 3)]
    definition = mock_render.call_args.kwargs["config"]
    assert isinstance(definition, Mapping)
    assert not {"charge", "ts_detect", "gif_ts"} & definition.keys()
    assert "surface_opacity" not in definition  # API applies mode defaults below explicit values.
    for key in ("transparent", "hide_bonds", "haptic", "idx", "cmap_symm", "cbar", "dof"):
        assert mock_render.call_args.kwargs[key] is None
        assert mock_gif.call_args.kwargs[key] is None


@pytest.mark.parametrize(("mode", "no_hy"), [(7, False), (0, True)])
def test_gif_vib_dispatches_options(cli_run, tmp_path, mode, no_hy):
    args = [
        str(STRUCTURES / "methanol.out"),
        "--gif-vib",
        str(mode),
        "--vib-scale",
        "2.5",
        "--vib-label",
        "--gradient",
        "bands",
        "--gradient-bands",
        "4",
        "-o",
        str(tmp_path / "mode.svg"),
        "-go",
        str(tmp_path / "mode.gif"),
    ]
    if no_hy:
        args.append("--no-hy")

    with patch.object(api, "render") as mock_static, patch.object(api, "render_gif") as mock_gif:
        result = cli_run(*args)

    assert result.returncode == 0
    for call in (mock_static.call_args, mock_gif.call_args):
        assert call.kwargs["gradient"] == "bands"
        assert call.kwargs["gradient_bands"] == 4
    assert mock_gif.call_args.kwargs["gif_vib"] == mode
    assert mock_gif.call_args.kwargs["vib_scale"] == 2.5
    assert mock_gif.call_args.kwargs["vib_label"] is True
    assert mock_gif.call_args.kwargs["hy"] is None
    assert mock_gif.call_args.kwargs["no_hy"] is no_hy


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("--gif-vib", "-1"), "zero-based mode index"),
        (("--gif-vib", "0", "--vib-scale", "0"), "vib_scale must be finite and > 0"),
        (("--gif-vib", "0", "--vib-frames", "3"), "positive multiple of 4"),
        (("--gif-vib", "0", "--only", "1"), "only/exclude atom filters"),
        (("--gif-trj", "--exclude", "1"), "only/exclude atom filters"),
        (("-o", "figure.unsupported"), "Unsupported output format"),
    ],
)
def test_rejects_invalid_options_before_loading(cli_run, args, message):
    with patch.object(api, "load") as loaded:
        result = cli_run(str(_CAFFEINE), *args, expect_error=True)
    assert result.returncode == 2
    loaded.assert_not_called()
    assert message in result.stderr


def test_cjson_camera_used_by_default(cli_run, tmp_path):
    """A CJSON camera is honoured unless --orient explicitly asks for PCA."""
    result = cli_run(str(STRUCTURES / "coronene_colors.cjson"), "-o", str(tmp_path / "out.svg"))
    assert result.returncode == 0
    assert (tmp_path / "out.svg").exists()
    assert "Applied saved camera orientation" in result.stderr


@pytest.mark.parametrize("flag", ["--orient", "--no-orient"])
def test_explicit_orient_flags_override_cjson_camera(cli_run, tmp_path, flag):
    """Both --orient (PCA) and --no-orient (raw coords) beat a saved camera."""
    definition = json.loads((STRUCTURES / "coronene_colors.cjson").read_text())
    camera = np.array(definition["properties"]["modelView"])
    angle = np.deg2rad(37.0)
    camera[:3, :3] = [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    definition["properties"]["modelView"] = camera.tolist()
    source = tmp_path / "camera.cjson"
    source.write_text(json.dumps(definition))
    raw = load(source, camera=False)
    assert not np.allclose(
        [data["position"] for _, data in load(source).graph.nodes(data=True)],
        [data["position"] for _, data in raw.graph.nodes(data=True)],
    )
    output = tmp_path / "out.svg"
    result = cli_run(str(source), flag, "-o", str(output))
    assert result.returncode == 0
    assert "Applied saved camera orientation" not in result.stderr

    orient = flag == "--orient"
    expected = ET.fromstring(str(render(raw, orient=orient)))
    positions = [(c.attrib["cx"], c.attrib["cy"], c.attrib["r"]) for c in expected.findall("{*}circle")]
    for actual in [ET.fromstring(output.read_text()), ET.fromstring(str(render(source, orient=orient)))]:
        assert actual.attrib["viewBox"] == expected.attrib["viewBox"]
        assert [(c.attrib["cx"], c.attrib["cy"], c.attrib["r"]) for c in actual.findall("{*}circle")] == positions


def test_var_atoms_is_forwarded_to_render_gif(cli_run, tmp_path):
    """--var-atoms opts the public GIF API into variable frame sizes."""
    trajectory = _write_var_atoms_traj(tmp_path)
    with patch.object(api, "render"), patch.object(api, "render_gif") as mock_render_gif:
        result = cli_run(
            str(trajectory),
            "--gif-trj",
            "--var-atoms",
            "-o",
            str(tmp_path / "static.svg"),
            "-go",
            str(tmp_path / "trajectory.gif"),
        )

    assert result.returncode == 0
    assert mock_render_gif.call_args.kwargs["var_atoms"] is True
    mol = mock_render_gif.call_args.args[0]
    assert isinstance(mol, api.Molecule)
    assert [len(source.data.atoms) for source in mol._trajectory_sources] == [2, 3]


def test_variable_atom_trajectory_cli_recommends_var_atoms(cli_run, tmp_path):
    """The CLI surfaces the exact opt-in guidance for an intentional count change."""
    trajectory = _write_var_atoms_traj(tmp_path)
    with patch.object(api, "render"):
        result = cli_run(
            str(trajectory),
            "--gif-trj",
            "-o",
            str(tmp_path / "static.svg"),
            "-go",
            str(tmp_path / "trajectory.gif"),
            expect_error=True,
        )

    assert (
        "Trajectory has non-uniform atom counts: first frame has 2 atoms, "
        "frame 1 has 3. If this is intentional, use --var-atoms"
    ) in result.stderr


def test_cli_rejects_conflicting_maps_before_opening_property_files(cli_run, tmp_path):
    output = tmp_path / "conflicting.svg"
    result = cli_run(
        str(_CAFFEINE),
        "--cmap",
        str(tmp_path / "absent-atoms.txt"),
        "--bond-cmap",
        str(tmp_path / "absent-bonds.txt"),
        "-o",
        str(output),
        expect_error=True,
    )
    assert "Atom and bond colormaps are mutually exclusive" in result.stderr
    assert "Traceback" not in result.stderr
    assert not output.exists()


def test_cli_hull_pores_dispatches_to_render(cli_run, tmp_path):
    """--hull pores is accepted by CLI parsing and forwarded to api.render(hull='pores')."""
    out = tmp_path / "pores.svg"
    with patch.object(api, "render") as mock_render:
        result = cli_run(str(_CAFFEINE), "--hull", "pores", "--no-orient", "-o", str(out))
    assert result.returncode == 0
    assert mock_render.call_args.kwargs["hull"] == "pores"


def test_cli_overlay_flags_preserve_preset_lists_and_flatten_commas(cli_run, tmp_path):
    """Omitted --overlay-unbond/bond/show do not wipe preset lists, and commas flatten."""
    preset = tmp_path / "ov.json"
    preset.write_text(json.dumps({"overlay": {"unbond": ["M-L"], "bond": ["1-2"], "show": ["C"]}}))
    out = tmp_path / "ov.svg"
    with patch.object(api, "render") as mock_render:
        result = cli_run(
            str(_CAFFEINE),
            "--config",
            str(preset),
            "--overlay",
            str(_CAFFEINE),
            "--overlay-atom-scale",
            "1.5",
            "--no-orient",
            "-o",
            str(out),
        )
    assert result.returncode == 0
    ov_cfg = mock_render.call_args.kwargs["config"]["overlay"]
    assert ov_cfg["unbond"] == ["M-L"]
    assert ov_cfg["bond"] == ["1-2"]
    assert ov_cfg["show"] == ["C"]
    assert ov_cfg["atom_scale"] == 1.5

    with patch.object(api, "render") as mock_render:
        result = cli_run(
            str(_CAFFEINE),
            "--overlay",
            str(_CAFFEINE),
            "--overlay-unbond",
            "1-2,3-4",
            "--overlay-bond",
            "5-6,7-8",
            "--no-orient",
            "-o",
            str(out),
        )
    assert result.returncode == 0
    ov_cfg = mock_render.call_args.kwargs["config"]["overlay"]
    assert ov_cfg["unbond"] == ["1-2", "3-4"]
    assert ov_cfg["bond"] == ["5-6", "7-8"]


def test_skeletal_label_color_resolved_and_validated():
    cfg = build_config({"skeletal_label_color": "navy"})
    assert cfg.skeletal_label_color == "#000080"
    with pytest.raises(ValueError, match="Unknown color"):
        build_config({"skeletal_label_color": "not_a_color"})


def test_cli_forwards_surface_and_rot_flags(monkeypatch, tmp_path):
    """CLI forwards --esp/--surf/--void/--cube-color flags and rejects -I with --rot."""
    dens_path = tmp_path / "dens.cube"
    esp_path = tmp_path / "esp.cube"
    xyz_path = tmp_path / "mol.xyz"
    dens_path.write_text("")
    esp_path.write_text("")
    xyz_path.write_text("1\n\nC 0 0 0\n")

    monkeypatch.setattr(api, "load", lambda *a, **kw: object())

    with patch.object(api, "render"), patch.object(api, "render_gif") as mock_gif:
        monkeypatch.setattr(
            sys,
            "argv",
            ["xyzrender", str(dens_path), "--esp", str(esp_path), "--surface-gradient-strength", "1.8", "--gif-rot"],
        )
        main()
    assert mock_gif.call_args.kwargs["esp"] == str(esp_path)
    assert mock_gif.call_args.kwargs["surface_gradient_strength"] == pytest.approx(1.8)

    with patch.object(api, "render") as mock_render:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "xyzrender",
                str(xyz_path),
                "--surf",
                "1-10",
                "--surf-layer",
                "back",
                "--void",
                "1-138",
                "--void-color",
                "orange",
            ],
        )
        main()
    assert mock_render.call_args.kwargs["surf"] == "1-10"
    assert mock_render.call_args.kwargs["surf_layer"] == "back"
    assert mock_render.call_args.kwargs["void"] == "1-138"
    assert mock_render.call_args.kwargs["void_color"] == "orange"

    with patch.object(api, "render") as mock_render:
        monkeypatch.setattr(
            sys, "argv", ["xyzrender", "--dens", "--cube-color", "teal", str(dens_path), "-o", str(tmp_path / "a.svg")]
        )
        main()
    assert mock_render.call_args.kwargs["cube_color"] == ["teal"]

    monkeypatch.setattr(sys, "argv", ["xyzrender", str(_CAFFEINE), "-I", "--rot", "x:-30"])
    with pytest.raises(SystemExit):
        main()
