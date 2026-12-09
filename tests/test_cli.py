"""Tests for CLI helpers and dispatch validation."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from xyzrender.cli import _basename, _parse_pairs

_ROOT = Path(__file__).resolve().parent.parent
_STRUCTURES = _ROOT / "examples" / "structures"
_CAFFEINE = _STRUCTURES / "caffeine.xyz"
_CLI_ENV = os.environ.copy()
_CLI_ENV["PYTHONPATH"] = str(_ROOT / "src") + (
    os.pathsep + _CLI_ENV["PYTHONPATH"] if _CLI_ENV.get("PYTHONPATH") else ""
)


def test_basename_from_xyz():
    assert _basename("molecule.xyz", from_stdin=False) == "molecule"


def test_basename_from_path():
    assert _basename("/path/to/caffeine.xyz", from_stdin=False) == "caffeine"


def test_basename_from_out_file():
    assert _basename("calc.out", from_stdin=False) == "calc"


def test_basename_stdin():
    assert _basename(None, from_stdin=True) == "graphic"


def test_basename_stdin_overrides_input():
    assert _basename("molecule.xyz", from_stdin=True) == "graphic"


def test_basename_none_not_stdin():
    assert _basename(None, from_stdin=False) == "graphic"


# ---------------------------------------------------------------------------
# _parse_pairs
# ---------------------------------------------------------------------------


def test_parse_pairs_single():
    assert _parse_pairs("1-6") == [(0, 5)]


def test_parse_pairs_multiple():
    assert _parse_pairs("1-6,3-4") == [(0, 5), (2, 3)]


def test_parse_pairs_empty():
    assert _parse_pairs("") == []
    assert _parse_pairs("   ") == []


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


@pytest.fixture
def cli_run(monkeypatch, capsys):
    """Run xyzrender.cli.main() in-process without subprocess startup overhead."""
    import io
    import logging
    from types import SimpleNamespace

    from xyzrender.cli import main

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
    from xml.etree import ElementTree as ET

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
    from io import StringIO
    from xml.etree import ElementTree as ET

    from xyzrender import load, render

    text = "2\n\nN 0 0 0\nN 0 0 1.1\n"
    piped = tmp_path / "piped.svg"
    views = []
    for orient, flags in [(None, []), (False, ["--no-orient"])]:
        result = _run_cli(*flags, "--measure", "-o", str(piped), stdin=text)
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == ["Bond Distances:", "     N1 - N2     1.100Å"]
        cli = ET.fromstring(piped.read_text())
        direct = ET.fromstring(str(render(load(StringIO(text)), orient=orient)))
        assert cli.attrib["viewBox"] == direct.attrib["viewBox"]
        actual = [(c.attrib["cx"], c.attrib["cy"]) for c in cli.findall("{*}circle")]
        expected = [(c.attrib["cx"], c.attrib["cy"]) for c in direct.findall("{*}circle")]
        assert actual == expected
        views.append(actual)
    assert views[0] != views[1]


@pytest.mark.parametrize("rebuild", [False, True])
def test_smiles_uses_api_source_policy(monkeypatch, tmp_path, rebuild):
    pytest.importorskip("rdkit", reason="rdkit required")
    from unittest.mock import patch

    from xyzrender import api, readers
    from xyzrender.cli import main

    output = tmp_path / "water.svg"
    argv = ["xyzrender", "--smi", "O", "--no-orient", "-o", str(output)]
    if rebuild:
        argv.append("--rebuild")
    monkeypatch.setattr(sys, "argv", argv)
    with (
        patch.object(readers, "build_graph", wraps=readers.build_graph) as builder,
        patch.object(api, "render", wraps=api.render) as rendered,
    ):
        main()
    assert builder.call_count == int(rebuild)
    mol = rendered.call_args.args[0]
    assert mol._input is not None
    assert mol._input.rebuild is rebuild
    assert (mol.graph.number_of_nodes(), mol.graph.number_of_edges()) == (3, 2)
    assert "</svg>" in output.read_text()
    assert output.with_suffix(".xyz").read_text().splitlines()[:2] == ["3", "O"]


def test_no_bo_preserves_loaded_chemistry(monkeypatch, tmp_path):
    from xyzrender import api
    from xyzrender.cli import main

    source = tmp_path / "nitrogen.xyz"
    source.write_text("2\n\nN 0 0 0\nN 0 0 1.1\n")
    requests = []
    monkeypatch.setattr(api, "render", lambda mol, **options: requests.append((mol, options["bo"])))
    monkeypatch.setattr(sys, "argv", ["xyzrender", str(source), "--no-bo", "--no-orient"])

    main()

    mol, bo = requests[0]
    assert bo is False
    assert mol.graph.edges[0, 1]["bond_order"] == 3.0
    assert [data["valence"] for _, data in mol.graph.nodes(data=True)] == [3.0, 3.0]
    assert [data["formal_charge"] for _, data in mol.graph.nodes(data=True)] == [0, 0]


def test_nci_flag_accepts_optional_type_groups(cli_run, tmp_path, monkeypatch):
    from unittest.mock import patch

    import xyzgraph

    from xyzrender.cli import main

    source = _STRUCTURES / "bimp.v000.xyz"
    all_out = tmp_path / "all.svg"
    hb_out = tmp_path / "hb.svg"

    all_result = cli_run(str(source), "--nci", "--no-grad", "--no-orient", "-o", str(all_out))
    monkeypatch.setattr(
        sys,
        "argv",
        ["xyzrender", str(source), "--nci", "hb", "--no-grad", "--no-orient", "--gif-rot", "y", "-o", str(hb_out)],
    )
    with (
        patch("xyzgraph.detect_ncis", wraps=xyzgraph.detect_ncis) as detected,
        patch("xyzrender.gif._render_rotation_gif") as animated,
    ):
        main()

    assert all_result.returncode == 0
    assert all_out.read_text().count("<circle") > hb_out.read_text().count("<circle")
    detected.assert_called_once()
    graph = animated.call_args.args[0].model.graph
    assert {data["nci_type"] for *_pair, data in graph.edges(data=True) if data.get("NCI")} == {"hbond_bifurcated"}


def test_bare_nci_flag_can_precede_input(cli_run, tmp_path):
    source = _STRUCTURES / "bimp.v000.xyz"
    output = tmp_path / "nci.svg"

    result = cli_run("--nci", str(source), "--no-grad", "--no-orient", "-o", str(output))

    assert result.returncode == 0
    assert output.exists()


@pytest.mark.skipif(not (_STRUCTURES / "caffeine_dens.cube").exists(), reason="fixture not found")
def test_cub_density_surface(cli_run, tmp_path):
    src = _STRUCTURES / "caffeine_dens.cube"
    cub = tmp_path / "caffeine_dens.cub"
    cub.write_bytes(src.read_bytes())
    out = tmp_path / "dens.svg"

    result = cli_run(str(cub), "--dens", "--ts", "-o", str(out))

    assert result.returncode == 0
    assert out.exists()
    assert result.stderr.count("ts_detect has no effect on cube input") == 1


@pytest.mark.skipif(not (_STRUCTURES / "ethanol.xyz").exists(), reason="fixture not found")
def test_cli_bond_cmap(cli_run, tmp_path):
    eth = _STRUCTURES / "ethanol.xyz"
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
    from xyzrender.cmap import bond_color_hex

    assert bond_color_hex(1.0, "coolwarm", 0.0, 1.0) in out.read_text()


@pytest.mark.skipif(
    not ((_STRUCTURES / "caffeine_dens.cube").exists() and (_STRUCTURES / "caffeine_esp.cube").exists()),
    reason="fixtures not found",
)
def test_cli_esp_uses_shared_cmap_palette(cli_run, tmp_path):
    dens = _STRUCTURES / "caffeine_dens.cube"
    esp = _STRUCTURES / "caffeine_esp.cube"
    out = tmp_path / "esp.svg"

    result = cli_run(str(dens), "--esp", str(esp), "--cmap-palette", "coolwarm", "--cbar", "-o", str(out))

    assert result.returncode == 0
    svg = out.read_text()
    assert "#b40426" in svg
    assert "#3b4cc0" in svg


def test_no_input_error(cli_run):
    result = cli_run(expect_error=True)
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


def test_gif_diffuse_ts_incompatible(cli_run):
    """--gif-diffuse + --gif-ts should error."""
    result = cli_run(str(_CAFFEINE), "--gif-diffuse", "--gif-ts", expect_error=True)
    assert result.returncode != 0


def test_gif_ts_manual_bonds_skip_auto_ts_load(monkeypatch, tmp_path):
    import sys
    from collections.abc import Mapping
    from unittest.mock import patch

    from xyzrender import api
    from xyzrender.cli import main

    source = _STRUCTURES / "sn2.out"
    argv = [
        "xyzrender",
        str(source),
        "--gif-ts",
        "--ts-bond",
        "1-3",
        "-o",
        str(tmp_path / "ts.svg"),
        "-go",
        str(tmp_path / "ts.gif"),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with (
        patch.object(api, "load", wraps=api.load) as mock_load,
        patch.object(api, "render") as mock_render,
        patch.object(api, "render_gif") as mock_gif,
    ):
        main()

    assert mock_load.call_args_list[0].kwargs["ts_detect"] is False
    assert mock_render.call_args.kwargs["ts_bonds"] == mock_gif.call_args.kwargs["ts_bonds"] == [(1, 3)]
    definition = mock_render.call_args.kwargs["config"]
    assert isinstance(definition, Mapping)
    assert not {"charge", "ts_detect", "gif_ts"} & definition.keys()
    assert "surface_opacity" not in definition  # API applies mode defaults below explicit values.
    for key in ("transparent", "hide_bonds", "haptic", "idx", "cmap_symm", "cbar", "dof", "flat_mo"):
        assert mock_render.call_args.kwargs[key] is None
        assert mock_gif.call_args.kwargs[key] is None


@pytest.mark.parametrize(("mode", "no_hy"), [(7, False), (0, True)])
def test_gif_vib_dispatches_options(monkeypatch, tmp_path, mode, no_hy):
    from unittest.mock import patch

    from xyzrender import api
    from xyzrender.cli import main

    argv = [
        "xyzrender",
        str(_STRUCTURES / "methanol.out"),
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
        argv.append("--no-hy")
    monkeypatch.setattr(sys, "argv", argv)

    with patch.object(api, "render") as mock_static, patch.object(api, "render_gif") as mock_gif:
        main()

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
def test_rejects_invalid_options_before_loading(monkeypatch, capsys, args, message):
    from unittest.mock import patch

    from xyzrender import api
    from xyzrender.cli import main

    monkeypatch.setattr(sys, "argv", ["xyzrender", str(_CAFFEINE), *args])
    with patch.object(api, "load") as loaded, pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    loaded.assert_not_called()
    assert message in capsys.readouterr().err


def test_hl_too_many_args(cli_run):
    """--hl with >2 arguments should error."""
    result = cli_run(str(_CAFFEINE), "--hl", "1-5", "red", "extra", expect_error=True)
    assert result.returncode != 0


def test_cjson_camera_used_by_default(cli_run, tmp_path):
    """A CJSON camera is honoured unless --orient explicitly asks for PCA."""
    result = cli_run(str(_STRUCTURES / "coronene_colors.cjson"), "-o", str(tmp_path / "out.svg"))
    assert result.returncode == 0
    assert (tmp_path / "out.svg").exists()
    assert "Applied saved camera orientation" in result.stderr


@pytest.mark.parametrize("flag", ["--orient", "--no-orient"])
def test_explicit_orient_flags_override_cjson_camera(cli_run, tmp_path, flag):
    """Both --orient (PCA) and --no-orient (raw coords) beat a saved camera."""
    import json
    from xml.etree import ElementTree as ET

    import numpy as np

    from xyzrender import load, render

    definition = json.loads((_STRUCTURES / "coronene_colors.cjson").read_text())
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


def test_var_atoms_is_forwarded_to_render_gif(monkeypatch, tmp_path):
    """--var-atoms opts the public GIF API into variable frame sizes."""
    import sys
    from unittest.mock import patch

    from xyzrender import api
    from xyzrender.cli import main

    trajectory = tmp_path / "variable.xyz"
    trajectory.write_text("2\nframe 0\nH 0 0 0\nH 0 0 0.7\n3\nframe 1\nH 0 0 0\nH 0 0 0.8\nH 0 0 1.6\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "xyzrender",
            str(trajectory),
            "--gif-trj",
            "--var-atoms",
            "-o",
            str(tmp_path / "static.svg"),
            "-go",
            str(tmp_path / "trajectory.gif"),
        ],
    )

    with patch.object(api, "render"), patch.object(api, "render_gif") as mock_render_gif:
        main()

    assert mock_render_gif.call_args.kwargs["var_atoms"] is True
    mol = mock_render_gif.call_args.args[0]
    assert isinstance(mol, api.Molecule)
    assert [len(source.data.atoms) for source in mol._trajectory_sources] == [2, 3]


def test_variable_atom_trajectory_cli_recommends_var_atoms(monkeypatch, tmp_path, capsys):
    """The CLI surfaces the exact opt-in guidance for an intentional count change."""
    import sys
    from unittest.mock import patch

    from xyzrender import api
    from xyzrender.cli import main

    trajectory = tmp_path / "variable.xyz"
    trajectory.write_text("2\nframe 0\nH 0 0 0\nH 0 0 0.7\n3\nframe 1\nH 0 0 0\nH 0 0 0.8\nH 0 0 1.6\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "xyzrender",
            str(trajectory),
            "--gif-trj",
            "-o",
            str(tmp_path / "static.svg"),
            "-go",
            str(tmp_path / "trajectory.gif"),
        ],
    )

    with patch.object(api, "render"), pytest.raises(SystemExit):
        main()

    assert (
        "Trajectory has non-uniform atom counts: first frame has 2 atoms, "
        "frame 1 has 3. If this is intentional, use --var-atoms"
    ) in capsys.readouterr().err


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


def test_cli_hull_pores_dispatches_to_render(monkeypatch, tmp_path):
    """--hull pores is accepted by CLI parsing and forwarded to api.render(hull='pores')."""
    from unittest.mock import patch

    from xyzrender import api
    from xyzrender.cli import main

    out = tmp_path / "pores.svg"
    monkeypatch.setattr(sys, "argv", ["xyzrender", str(_CAFFEINE), "--hull", "pores", "--no-orient", "-o", str(out)])
    with patch.object(api, "render") as mock_render:
        main()
    assert mock_render.call_args.kwargs["hull"] == "pores"


def test_cli_overlay_flags_preserve_preset_lists_and_flatten_commas(monkeypatch, tmp_path):
    """Omitted --overlay-unbond/bond/show do not wipe preset lists, and commas flatten."""
    import json
    from unittest.mock import patch

    from xyzrender import api
    from xyzrender.cli import main

    preset = tmp_path / "ov.json"
    preset.write_text(json.dumps({"overlay": {"unbond": ["M-L"], "bond": ["1-2"], "show": ["C"]}}))
    out = tmp_path / "ov.svg"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "xyzrender",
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
        ],
    )
    with patch.object(api, "render") as mock_render:
        main()
    ov_cfg = mock_render.call_args.kwargs["config"]["overlay"]
    assert ov_cfg["unbond"] == ["M-L"]
    assert ov_cfg["bond"] == ["1-2"]
    assert ov_cfg["show"] == ["C"]
    assert ov_cfg["atom_scale"] == 1.5

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "xyzrender",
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
        ],
    )
    with patch.object(api, "render") as mock_render:
        main()
    ov_cfg = mock_render.call_args.kwargs["config"]["overlay"]
    assert ov_cfg["unbond"] == ["1-2", "3-4"]
    assert ov_cfg["bond"] == ["5-6", "7-8"]


def test_skeletal_label_color_resolved_and_validated():
    from xyzrender.config import build_config

    cfg = build_config({"skeletal_label_color": "navy"})
    assert cfg.skeletal_label_color == "#000080"
    with pytest.raises(ValueError, match="Unknown color"):
        build_config({"skeletal_label_color": "not_a_color"})
