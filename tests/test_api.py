"""Tests for the public Python API: load(), render(), build_config(), measure().

Overlays and style params are tested in combinations where possible to
minimise the number of full render calls.
"""

import copy
import inspect
import json
import re
import subprocess
import sys
import tracemalloc
from dataclasses import fields
from io import StringIO
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch
from xml.etree import ElementTree as ET

import networkx as nx
import numpy as np
import pytest
from xyzgraph.nci import NCIData

from tests.conftest import STRUCTURES, make_graph
from xyzrender import align, api, appearance, build_config, load, measure, readers, render, render_gif, renderer
from xyzrender import config as cfg_mod
from xyzrender.align import _greedy_nn
from xyzrender.annotations import AtomValueLabel, check_atom, parse_annotations
from xyzrender.api import EnsembleFrames, Molecule, SVGResult, _prepare_source_style
from xyzrender.appearance import _stereocenter_hydrogens, bind_appearance, capture_hydrogen_visibility
from xyzrender.bond_rules import apply_bond_rules
from xyzrender.cmap import bond_color_hex
from xyzrender.config import _merge_onto_default, load_config
from xyzrender.diffuse import diffuse_frames
from xyzrender.hull import resolve_hull_rings
from xyzrender.inputs import parse_qe_input
from xyzrender.interlock import compute_interlock_polygons
from xyzrender.mcs import _ring_seeds
from xyzrender.measure import all_bond_angles, print_measurements
from xyzrender.nci_filter import _filter_nci_types, resolve_nci_types
from xyzrender.overlay import align as overlay_align
from xyzrender.pore import _build_metal_net, _CoarseResult
from xyzrender.scene import (
    CellOptions,
    HullOptions,
    ProteinOptions,
    StyleOptions,
    SurfaceOptions,
    _apply_cell_config,
    _filter_molecule_atoms,
    _resolve_atom_opacity,
    _resolve_bond_cmap,
    _resolve_ensemble_colors,
    resolve_source_indices,
)
from xyzrender.selectors import original_index_map, resolve_atom_indices
from xyzrender.types import (
    ATOM_APPEARANCE,
    BOND_APPEARANCE,
    CellData,
    ElementStyle,
    RenderConfig,
    SceneState,
    StyleRegion,
    VectorArrow,
)

# ---------------------------------------------------------------------------
# load()
# ---------------------------------------------------------------------------


def test_load_returns_molecule(caffeine):
    assert isinstance(caffeine, Molecule)
    assert caffeine.graph.number_of_nodes() > 0
    assert caffeine.cube_data is None
    assert caffeine.cell_data is None
    assert caffeine.oriented is False


@pytest.mark.parametrize("ts_detect", [False, True])
def test_load_cube_sets_cube_data(caplog, ts_detect):
    mol = load(STRUCTURES / "caffeine_homo.cube", ts_detect=ts_detect)
    assert mol.cube_data is not None
    assert mol.graph.number_of_nodes() > 0
    assert ("ts_detect has no effect on cube input" in caplog.text) is ts_detect


def test_load_cell_sets_cell_data(caffeine_cell):
    assert caffeine_cell.cell_data is not None
    assert caffeine_cell.cell_data.lattice.shape == (3, 3)


def test_load_stream_retains_state_cell_and_first_frame_boundary(tmp_path):
    text = '1\nLattice="10 0 0 0 10 0 0 0 10" Origin="1 2 3" charge=-1 multiplicity=1\nCl 1.2 2.3 3.4\n'
    stream = StringIO("skip this prefix\n" + text + "malformed unused frame\n")
    stream.readline()

    mol = load(stream)

    assert mol._input is not None
    assert mol.cell_data is not None
    assert mol.graph.graph["total_charge"] == -1
    assert mol._input.charge == -1
    assert mol._input.multiplicity == 1
    np.testing.assert_array_equal(mol.cell_data.lattice, np.eye(3) * 10)
    np.testing.assert_array_equal(mol.cell_data.cell_origin, [1, 2, 3])
    assert mol._input.data.atoms == [("Cl", (1.2, 2.3, 3.4))]
    assert not stream.closed
    assert stream.readline() == "malformed unused frame\n"

    path = tmp_path / "stream.xyz"
    path.write_text(text + "malformed unused frame\n")
    with path.open() as handle:
        load(handle)
        assert handle.tell() == len(text)
        assert handle.readline() == "malformed unused frame\n"

    bare = StringIO("* xyz -1 1\n17 1.2 2.3 3.4\n*\n")
    inherited = load(bare)
    overridden = load(
        StringIO(text.replace("charge=-1 multiplicity=1", "charge=1 multiplicity=3")), charge=-1, multiplicity=1
    )
    assert inherited._input is not None
    assert overridden._input is not None
    assert (inherited._input.charge, inherited._input.multiplicity) == (-1, 1)
    assert inherited._input.data.atoms == mol._input.data.atoms
    assert (overridden._input.charge, overridden._input.multiplicity) == (-1, 1)
    assert overridden.graph.graph["total_charge"] == -1


def test_load_nci_detect():
    # nci_detect marks NCI edges; molecule must still load correctly
    mol = load(STRUCTURES / "ethanol.xyz", nci_detect=True)
    assert mol.graph.number_of_nodes() > 0


def test_load_nci_detect_filters_by_group():
    mol = load(STRUCTURES / "bimp.v000.xyz", nci_detect=["hb"])

    nci_types = {data["nci_type"] for *_edge, data in mol.graph.edges(data=True) if data.get("NCI")}
    assert nci_types == {"hbond_bifurcated"}
    assert all(data.get("symbol") != "*" for _, data in mol.graph.nodes(data=True))


def test_nci_type_groups_and_exact_names_resolve_distinctly():
    assert resolve_nci_types("hbond") == {"hbond"}
    assert resolve_nci_types("HB") == {"hbond", "hbond_bifurcated", "hb_pi"}
    assert resolve_nci_types("pi") == {
        "anion_pi",
        "cation_pi",
        "ch_pi",
        "halogen_pi",
        "hb_pi",
        "pi_pi_domain_domain",
        "pi_pi_parallel",
        "pi_pi_ring_domain",
        "pi_pi_t_shaped",
    }
    assert resolve_nci_types("ion") == {"anion_pi", "cation_lp", "cation_pi", "ionic", "salt_bridge"}
    assert resolve_nci_types("hb, ionic") == {"hbond", "hbond_bifurcated", "hb_pi", "ionic"}
    assert resolve_nci_types(True) is None
    assert resolve_nci_types("all") is None
    assert resolve_nci_types(False) == frozenset()
    ncis = [NCIData("hbond", (0,), (1,), (), {}, 1.0)]
    assert _filter_nci_types(ncis, resolve_nci_types(True)) is ncis
    assert _filter_nci_types(ncis, resolve_nci_types(False)) == []


def test_nci_type_selection_rejects_unknown_names():
    with pytest.raises(ValueError, match="Unknown NCI type or group 'dispersion'"):
        resolve_nci_types("dispersion")

    source = StringIO("2\n\nN 0 0 0\nN 0 0 1.1\n")
    with pytest.raises(ValueError, match="Unknown NCI type or group 'dispersion'"):
        load(source, nci_detect="dispersion")
    assert source.tell() == 0


def test_render_detect_nci_filters_without_mutating_molecule():
    mol = load(STRUCTURES / "bimp.v000.xyz")
    original_nodes = mol.graph.number_of_nodes()
    original_edges = mol.graph.number_of_edges()

    svg = str(render(mol, nci=["hb"], orient=False))

    assert "stroke-dasharray" in svg
    assert mol.graph.number_of_nodes() == original_nodes
    assert mol.graph.number_of_edges() == original_edges
    assert not any(data.get("NCI") for *_edge, data in mol.graph.edges(data=True))


def test_render_refilters_previously_detected_ncis():
    mol = load(STRUCTURES / "bimp.v000.xyz", nci_detect=True)
    original_nci_types = {data["nci_type"] for *_edge, data in mol.graph.edges(data=True) if data.get("NCI")}

    svg = str(render(mol, nci=["hb"], orient=False))

    assert "stroke-dasharray" in svg
    assert {data["nci_type"] for *_edge, data in mol.graph.edges(data=True) if data.get("NCI")} == original_nci_types


def test_render_can_change_a_previous_nci_selection():
    mol = load(STRUCTURES / "bimp.v000.xyz", nci_detect=["hb"])
    original_rings = {frozenset(ring) for ring in mol.graph.graph["aromatic_rings"]}

    with (
        patch("xyzrender.renderer.drawing_scene", wraps=renderer.drawing_scene) as drawing,
        patch("xyzrender.renderer._paint_svg", return_value="<svg />"),
    ):
        render(mol, nci=["pi"], exclude="2", orient=False)

    rendered_graph = drawing.call_args.args[0]
    nci_types = {data["nci_type"] for *_edge, data in rendered_graph.edges(data=True) if data.get("NCI")}
    assert nci_types == {"pi_pi_parallel", "pi_pi_t_shaped"}
    for sites in rendered_graph.graph["nci_centroid_sites"].values():
        assert frozenset(rendered_graph.nodes[node]["_xyzrender_original_index"] for node in sites) in original_rings


def test_load_smiles():
    pytest.importorskip("rdkit", reason="rdkit required")
    mol = load("CCO", smiles=True)
    assert isinstance(mol, Molecule)
    assert mol.graph.number_of_nodes() > 0


@pytest.mark.parametrize("collection", ["ensemble", "trajectory"])
def test_load_rejects_smiles_collections(collection):
    with pytest.raises(ValueError, match=f"{collection} requires a trajectory source, not a SMILES string"):
        load("CCO", smiles=True, ensemble=collection == "ensemble", trajectory=collection == "trajectory")


def test_load_warns_when_mol_frame_is_ignored(caplog):
    load(STRUCTURES / "caffeine.xyz", mol_frame=1)
    assert "mol_frame has no effect" in caplog.text


def test_load_cjson_mol_frame(tmp_path):
    source = tmp_path / "frames.cjson"
    source.write_text(
        '{"chemicalJson":1,"atoms":{"elements":{"number":[6,6]},'
        '"coords":{"3dSets":[[0,0,0,1.5,0,0],[0,0,0,0,2.5,0]]}},'
        '"bonds":{"connections":{"index":[0,1]},"order":[1]}}'
    )

    mol = load(source, mol_frame=1)

    assert mol.graph.nodes[1]["position"] == (0.0, 2.5, 0.0)


# ---------------------------------------------------------------------------
# SVGResult
# ---------------------------------------------------------------------------


def test_svgresult_str(caffeine, tmp_path):
    result = render(caffeine, orient=False)
    assert isinstance(result, SVGResult)
    svg = str(result)
    assert svg.startswith("<svg")
    assert "</svg>" in svg
    display = result._repr_svg_()
    assert display.startswith("<svg")
    root = ET.fromstring(display)
    assert (root.get("width"), root.get("height")) == ("500", "auto")
    out = tmp_path / "mol.svg"
    result.save(out)
    assert out.read_text() == svg


def test_render_svg_ids_are_unique_across_processes():
    structure = STRUCTURES / "ethanol.xyz"
    src = Path(__file__).parent.parent / "src"
    script = (
        f"import sys; sys.path.insert(0, {str(src)!r}); "
        "from xyzrender import load, render; "
        f"print(render(load({str(structure)!r}), orient=False, gradient=True)._repr_svg_())"
    )

    svgs = [
        subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True).stdout
        for _ in range(2)
    ]
    id_sets = [set(re.findall(r'id="([^"]+)', svg)) for svg in svgs]

    assert id_sets[0]
    assert id_sets[0].isdisjoint(id_sets[1])


# ---------------------------------------------------------------------------
# render() — basic input types
# ---------------------------------------------------------------------------


def test_render_path_and_output_admission(tmp_path, monkeypatch):
    result = render(STRUCTURES / "ethanol.xyz", orient=False)
    assert isinstance(result, SVGResult)

    def unexpected_admission(*_args, **_kwargs):
        pytest.fail("unsupported output must be rejected before source admission")

    monkeypatch.setattr("xyzrender.api._resolve_render_molecule", unexpected_admission)
    with pytest.raises(ValueError, match="Unsupported output format"):
        render("unread-source.xyz", output=tmp_path / "figure.unsupported")


def _linear_test_molecule() -> Molecule:
    g = make_graph(
        [("C", (0.0, 0.0, 0.0)), ("O", (1.2, 0.0, 0.0)), ("N", (2.4, 0.0, 0.0)), ("Na", (0.0, 20.0, 0.0))],
        [(0, 1), (1, 2)],
    )
    return Molecule(g)


def test_render_exclude_removes_atoms_and_incident_bonds():
    svg = str(render(_linear_test_molecule(), exclude="2", orient=False, gradient=False))
    assert svg.count("<circle ") == 3
    assert "<line " not in svg


def test_render_only_keeps_atoms_and_intra_bonds():
    svg = str(render(_linear_test_molecule(), only="1-3", orient=False, gradient=False))
    assert svg.count("<circle ") == 3
    assert svg.count("<line ") == 2


@pytest.mark.parametrize("animated", [False, True])
@pytest.mark.parametrize("source_kind", ["path", "model", "filtered", "ensemble", "filtered_ensemble"])
def test_render_unwrap_preserves_full_scaffold_chemistry(tmp_path, monkeypatch, animated, source_kind):
    path = tmp_path / "wrapped_water.xyz"
    path.write_text('3\nLattice="10 0 0 0 10 0 0 0 10"\nO .2 .2 .2\nH 9.24 .2 .2\nH .2 1.16 .2\n' * 2)
    ensemble = source_kind in {"ensemble", "filtered_ensemble"}
    filtered = source_kind in {"filtered", "filtered_ensemble"}
    mol = None
    before = None
    before_atoms = None
    before_positions = None
    before_sources = None
    if source_kind != "path":
        mol = load(path, ensemble=ensemble)
        if filtered:
            mol = _filter_molecule_atoms(mol, only="2")
        assert mol._input is not None
        before = mol.copy()
        before_atoms = copy.deepcopy(mol._input.data.atoms)
        if mol.ensemble is not None:
            before_positions = mol.ensemble.positions.copy()
            before_sources = copy.deepcopy([source.data.atoms for source in mol.ensemble._sources])
    observed = []

    def capture(scene, *args, **kwargs):
        observed.append(scene.model.graph if animated else scene)
        return scene

    target = "xyzrender.gif._render_rotation_gif" if animated else "xyzrender.renderer.drawing_scene"
    monkeypatch.setattr(target, capture)
    monkeypatch.setattr("xyzrender.renderer._paint_svg", lambda _scene: "<svg/>")
    molecule = path if mol is None else mol
    with patch("xyzrender.readers.build_source", wraps=readers.build_source) as build:
        if animated:
            render_gif(
                molecule,
                gif_rot="y",
                output=tmp_path / "water.gif",
                unwrap=True,
                ghosts=False,
                axes=False,
                no_cell=True,
                orient=False,
            )
        else:
            render(molecule, unwrap=True, ghosts=False, axes=False, no_cell=True, orient=False)
    if source_kind == "path":
        build.assert_called_once()
        (source,) = build.call_args.args
        np.testing.assert_allclose(
            [p for _, p in source.data.atoms], [[0.2, 0.2, 0.2], [-0.76, 0.2, 0.2], [0.2, 1.16, 0.2]], atol=1e-8
        )
    (graph,) = observed
    expected = [[-0.76, 0.2, 0.2]] if filtered else [[0.2, 0.2, 0.2], [-0.76, 0.2, 0.2], [0.2, 1.16, 0.2]]
    frame_count = 2 if ensemble else 1
    assert graph.number_of_nodes() == frame_count * len(expected)
    for frame in range(frame_count):
        atoms = [data for _, data in graph.nodes(data=True) if data.get("molecule_index", 0) == frame]
        positions = np.array([data["position"] for data in atoms])
        if ensemble:
            positions[:, 2] += expected[0][2] - positions[0, 2]  # Ignore constant display depth per conformer.
        np.testing.assert_allclose(positions, expected, atol=1e-8)
        assert [data["formal_charge"] for data in atoms] == ([0] if filtered else [0, 0, 0])
        assert [data["valence"] for data in atoms] == ([1] if filtered else [2, 1, 1])
    assert graph.number_of_edges() == frame_count * (0 if filtered else 2)
    assert all(
        {graph.nodes[a]["symbol"], graph.nodes[b]["symbol"]} == {"O", "H"}
        and graph.nodes[a].get("molecule_index", 0) == graph.nodes[b].get("molecule_index", 0)
        for a, b in graph.edges
    )
    if mol is not None:
        assert before is not None
        assert mol._input is not None
        assert mol.cell_data is not None
        assert before.cell_data is not None
        assert list(mol.graph.nodes(data=True)) == list(before.graph.nodes(data=True))
        assert list(mol.graph.edges(data=True)) == list(before.graph.edges(data=True))
        assert mol._input.data.atoms == before_atoms
        np.testing.assert_array_equal(mol.cell_data.lattice, before.cell_data.lattice)
        if mol.ensemble is not None:
            np.testing.assert_array_equal(mol.ensemble.positions, before_positions)
            assert before_sources is not None
            for source, atoms in zip(mol.ensemble._sources, before_sources, strict=True):
                assert source.data.atoms == atoms
                assert source.cell_data is not None
                np.testing.assert_array_equal(source.cell_data.lattice, np.eye(3) * 10)
                np.testing.assert_array_equal(source.cell_data.cell_origin, np.zeros(3))


def test_filtered_graph_selectors_use_original_indices():
    filtered = _filter_molecule_atoms(_linear_test_molecule(), only="2-3")

    assert list(filtered.graph.nodes()) == [0, 1]
    assert resolve_atom_indices("2", filtered.graph) == {0}
    assert resolve_atom_indices("3", filtered.graph) == {1}


def test_filtered_annotations_use_original_indices():
    filtered = _filter_molecule_atoms(_linear_test_molecule(), only="2-3")
    assert parse_annotations([["2", "mark"]], None, filtered.graph) == [AtomValueLabel(0, "mark")]


def test_filtered_annotations_reject_excluded_original_index():
    filtered = _filter_molecule_atoms(_linear_test_molecule(), exclude="2")
    with pytest.raises(ValueError, match="may have been excluded"):
        parse_annotations([["2", "mark"]], None, filtered.graph)


def test_filter_then_highlight_list_uses_original_indices():
    with patch.object(renderer, "_paint_svg", wraps=renderer._paint_svg) as paint:
        svg = str(
            render(
                _linear_test_molecule(),
                exclude="2",
                highlight=[4, 3, 4],
                regions=[([4, 3, 4], "flat")],
                glow=[4, 3, 4],
                atom_opacity=[([4, 3, 4], 0.4), ([4], 0.7)],
                orient=False,
                gradient=False,
                fog=False,
                hy=True,
            )
        )
    cfg = paint.call_args.args[0].config
    assert cfg.highlight_groups[0].indices == [2, 1, 2]
    assert cfg.style_regions[0].indices == [2, 1, 2]
    assert cfg.glow_indices == [1, 2]
    assert cfg.atom_opacity == {1: 0.4, 2: 0.7}
    assert "#da70d6" in svg


def test_auto_orient_runs_after_atom_filter(monkeypatch):
    seen_shapes = []
    original = align.pca_transform

    def record_pca_fit(pos, *args, **kwargs):
        seen_shapes.append(pos.shape)
        return original(pos, *args, **kwargs)

    monkeypatch.setattr(align, "pca_transform", record_pca_fit)
    render(_linear_test_molecule(), only="1-3")
    assert seen_shapes == [(3, 3)]


def test_filter_preserves_cell_data_for_periodic():
    mol = load(STRUCTURES / "caffeine_cell.xyz", vibration_mode=0)
    assert mol.cell_data is not None

    filtered = _filter_molecule_atoms(mol, only="C,N")

    assert filtered.cell_data is not None
    assert filtered.cell_data is not mol.cell_data
    assert filtered.graph is not mol.graph
    assert filtered._input is mol._input
    assert mol._vibration is not None
    assert filtered._vibration is mol._vibration
    assert filtered._source().atoms == mol._source().atoms
    assert {filtered.graph.nodes[n]["symbol"] for n in filtered.graph.nodes()} == {"C", "N"}


def test_render_periodic_with_only_filter(caffeine_cell, tmp_path):
    result = render(caffeine_cell, only="C,N", orient=False, output=tmp_path / "cell_only.svg")
    assert isinstance(result, SVGResult)
    assert 'class="cell-edge"' in (tmp_path / "cell_only.svg").read_text()


def test_render_periodic_filter_then_supercell_replicates(caffeine_cell):
    unit = str(render(caffeine_cell, only="C,N", orient=False))
    super_2x = str(render(caffeine_cell, only="C,N", supercell=(2, 1, 1), orient=False))

    assert super_2x.count("<circle ") > unit.count("<circle ")
    assert 'class="cell-edge"' in super_2x


# ---------------------------------------------------------------------------
# render() — overlays (grouped to share render cost)
# ---------------------------------------------------------------------------


def test_render_ts_and_nci_bonds(caffeine):
    """1-indexed ts_bonds and nci_bonds are accepted and produce valid SVG."""
    with patch.object(renderer, "_paint_svg", wraps=renderer._paint_svg) as paint:
        result = render(caffeine, ts_bonds=[(5, 1), (1, 5), (5, 1)], nci_bonds=[(2, 7)], orient=False)
    cfg = paint.call_args.args[0].config
    assert cfg.ts_bonds == [(4, 0), (0, 4), (4, 0)]
    assert cfg.nci_bonds == [(1, 6)]
    assert str(result).startswith("<svg")


def test_render_vdw_all(ethanol):
    svg = str(render(ethanol, vdw=True, orient=False))
    assert re.search(r'fill="url\(#[^\"]*vgi?\d+\)"', svg)
    disabled = str(render(ethanol, config={"show_vdw": True}, vdw=False, orient=False))
    assert not re.search(r'fill="url\(#[^\"]*vgi?\d+\)"', disabled)
    empty_list = str(render(ethanol, vdw=[], orient=False))
    assert not re.search(r'fill="url\(#[^\"]*vgi?\d+\)"', empty_list)
    empty_sel = str(render(ethanol, vdw="Fe", orient=False))
    assert not re.search(r'fill="url\(#[^\"]*vgi?\d+\)"', empty_sel)


def test_render_vdw_specific(ethanol):
    definition = {"vdw_indices": [2], "colors": {"O": "teal"}}
    with patch.object(renderer, "_paint_svg", wraps=renderer._paint_svg) as painter:
        result = render(ethanol, config=definition, vdw=[1, 3], exclude="2", orient=False)
    assert str(result).startswith("<svg")
    graph = painter.call_args.args[0].graph
    assert [node for node, data in graph.nodes(data=True) if data[ATOM_APPEARANCE].vdw] == [0, 1]
    assert definition == {"vdw_indices": [2], "colors": {"O": "teal"}}

    direct_cfg = RenderConfig(vdw_indices=[2])
    with patch.object(renderer, "_paint_svg", wraps=renderer._paint_svg) as painter:
        direct_svg = str(render(ethanol, config=direct_cfg, orient=False))
    assert re.search(r'fill="url\(#[^\"]*vgi?\d+\)"', direct_svg)
    assert [node for node, data in painter.call_args.args[0].graph.nodes(data=True) if data[ATOM_APPEARANCE].vdw] == [2]


def test_render_idx(caffeine):
    """Index label modes: bool, 's', 'n', 'sn'."""
    for mode in (True, "s", "n", "sn"):
        assert str(render(caffeine, idx=mode, orient=False)).startswith("<svg")


@pytest.mark.parametrize(
    ("extra_kwargs", "expected_tokens"),
    [
        ({}, ["<svg"]),
        ({"cmap_palette": "coolwarm", "cbar": True}, ["#b40426", "#3b4cc0"]),
    ],
    ids=["default-palette", "coolwarm-cbar"],
)
def test_render_atom_cmap(caffeine, extra_kwargs, expected_tokens):
    n = caffeine.graph.number_of_nodes()
    cmap = {i + 1: float(i) / n for i in range(n)}
    svg = str(render(caffeine, cmap=cmap, cmap_range=(0.0, 1.0), orient=False, **extra_kwargs))
    assert svg.startswith("<svg")
    for token in expected_tokens:
        assert token in svg


@pytest.mark.parametrize(
    ("bond_cmap", "extra_kwargs", "check_cbar"),
    [
        ({(2, 3): 0.0, (1, 2): 1.0}, {"fog": False}, False),
        ({(2, 3): 1.0}, {"cbar": True}, True),
    ],
    ids=["colors", "colorbar"],
)
def test_render_bond_cmap(ethanol, bond_cmap, extra_kwargs, check_cbar):
    vmin, vmax = 0.0, 1.0
    svg = str(
        render(
            ethanol,
            bond_cmap=bond_cmap,
            cmap_range=(vmin, vmax),
            cmap_palette="coolwarm",
            orient=False,
            **extra_kwargs,
        )
    )
    assert svg.startswith("<svg")
    if check_cbar:
        assert "linearGradient" in svg or "stop-color" in svg
    else:
        assert bond_color_hex(vmin, "coolwarm", vmin, vmax) in svg
        assert bond_color_hex(vmax, "coolwarm", vmin, vmax) in svg


@pytest.mark.parametrize("from_file", [False, True])
def test_render_missing_bond_cmap_does_not_mutate_input(ethanol, tmp_path, from_file):
    mol = ethanol.copy()
    i, j = next((i, j) for i in mol.graph for j in mol.graph if i < j and not mol.graph.has_edge(i, j))
    original_edges = set(mol.graph.edges)
    values: Any = {(i + 1, j + 1): 0.5}
    if from_file:
        values = tmp_path / "bonds.txt"
        values.write_text(f"{i + 1} {j + 1} 0.5\n")
    svg = str(render(mol, bond_cmap=values, orient=False))
    assert "stroke-dasharray" in svg
    assert set(mol.graph.edges) == original_edges
    again = str(render(mol, bond_cmap=values, orient=False))
    assert re.sub(r"x[0-9a-f]{32}", "", again) == re.sub(r"x[0-9a-f]{32}", "", svg)


def test_render_bond_cmap_rejects_self_pair_without_mutation(ethanol):
    mol = ethanol.copy()
    before = set(mol.graph.edges)
    with pytest.raises(ValueError, match="atom indices must differ"):
        render(mol, bond_cmap={(1, 1): 0.5})
    assert set(mol.graph.edges) == before


@pytest.mark.parametrize("from_file", [False, True])
def test_bond_cmap_keeps_original_atom_numbers_after_filtering(ethanol, tmp_path, monkeypatch, from_file):
    values: Any = {(2, 3): 0.5}
    if from_file:
        values = tmp_path / "bonds.txt"
        values.write_text("2 3 0.5\n")
    captured = {}

    def capture(scene, **kwargs):
        captured["cmap"] = scene.config.bond_cmap
        return "<svg />"

    monkeypatch.setattr("xyzrender.renderer._paint_svg", capture)
    render(ethanol, only="2,3", bond_cmap=values)
    assert captured["cmap"] == {(0, 1): 0.5}


@pytest.mark.parametrize("from_file", [False, True])
def test_resolve_bond_cmap_is_topology_readonly(ethanol, tmp_path, from_file):
    graph = ethanol.graph.copy()
    assert not graph.has_edge(2, 3)
    values: Any = {(3, 4): 0.5}
    if from_file:
        values = tmp_path / "bonds.txt"
        values.write_text("3 4 0.5\n")
    out = _resolve_bond_cmap(values, graph, mapping=original_index_map(graph, real_atoms=True))
    assert out[(2, 3)] == 0.5
    assert not graph.has_edge(2, 3)


# ---------------------------------------------------------------------------
# render() — hydrogen flags
# ---------------------------------------------------------------------------


def test_render_hy_flags(caffeine):
    svg_all = str(render(caffeine, hy=True, orient=False))
    svg_none = str(render(caffeine, no_hy=True, orient=False))
    assert svg_all.count("<circle") > svg_none.count("<circle")
    h = next(node for node, data in caffeine.graph.nodes(data=True) if data["symbol"] == "H")
    conflict = str(render(caffeine, config=build_config("default"), hy=[h + 1], no_hy=True, orient=False))
    assert conflict.count("<circle") == svg_none.count("<circle")


def test_render_hy_specific(caffeine):
    render(caffeine, hy=[1], orient=False)


@pytest.mark.parametrize("kwarg", ["nci_bonds", "ts_bonds"])
def test_render_no_hy_keeps_h_in_manual_bond(caffeine, kwarg):
    """A C-H referenced by a manual NCI or TS bond must stay visible under --no-hy."""
    h_idx = next(
        n
        for n in caffeine.graph.nodes()
        if caffeine.graph.nodes[n]["symbol"] == "H"
        and all(caffeine.graph.nodes[m]["symbol"] == "C" for m in caffeine.graph.neighbors(n))
    )
    heavy_idx = next(n for n in caffeine.graph.nodes() if caffeine.graph.nodes[n]["symbol"] in ("O", "N"))

    n_no_hy = str(render(caffeine, no_hy=True, orient=False)).count("<circle")
    pair = [(h_idx + 1, heavy_idx + 1)]
    n_with_bond = str(
        render(
            caffeine,
            no_hy=True,
            orient=False,
            nci_bonds=pair if kwarg == "nci_bonds" else None,
            ts_bonds=pair if kwarg == "ts_bonds" else None,
        )
    ).count("<circle")
    assert n_with_bond == n_no_hy + 1


def _tetrahedral_carbon_graph(substituents: tuple[str, str, str, str]) -> nx.Graph:
    """Build a tetrahedral carbon with the given substituent symbols."""
    positions = [(1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0)]
    atoms = [("C", (0.0, 0.0, 0.0)), *zip(substituents, positions, strict=True)]
    return make_graph(atoms, [(0, i) for i in range(1, 5)])


def test_stereocenter_hydrogens():
    assert _stereocenter_hydrogens(_tetrahedral_carbon_graph(("H", "F", "Cl", "Br"))) == {1}
    assert _stereocenter_hydrogens(_tetrahedral_carbon_graph(("H", "F", "F", "Br"))) == set()


def test_render_wires_stereocenter_hydrogens(monkeypatch):
    graph = _tetrahedral_carbon_graph(("H", "F", "Cl", "Br"))
    calls = []

    def track_call(render_graph):
        calls.append(render_graph.copy())
        return {1}

    monkeypatch.setattr(appearance, "_stereocenter_hydrogens", track_call)
    render(Molecule(graph), no_hy=True, orient=False, gradient=False)

    assert len(calls) == 1
    assert nx.utils.graphs_equal(calls[0], graph)


# ---------------------------------------------------------------------------
# render() — style params
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["flat", "paton"])
def test_render_preset_smoke(caffeine, preset):
    assert str(render(caffeine, config=preset, orient=False)).startswith("<svg")


def test_render_preset_graph(caffeine):
    svg = str(render(caffeine, config="graph", orient=False))
    assert svg.startswith("<svg")
    assert 'stroke="#202124"' in svg
    circle_fills = re.findall(r'<circle[^>]*fill="([^"]+)"', svg)
    assert circle_fills
    assert "#ffffff" not in set(circle_fills)
    line_strokes = re.findall(r'<line[^>]*stroke="([^"]+)"', svg)
    assert line_strokes
    assert set(line_strokes) == {"#27a8ad"}
    first_line = svg.find("<line")
    first_circle = svg.find("<circle")
    assert first_line != -1
    assert first_circle != -1
    assert first_line < first_circle


def test_render_preset_graph_no_wash(caffeine):
    cfg = build_config("graph")
    cfg.atom_wash = 0.0
    svg = str(render(caffeine, config=cfg, orient=False))
    # With wash=0, fills are the raw element colors (e.g. "#202124" for C/H)
    assert 'fill="#202124"' in svg


@pytest.mark.parametrize(
    ("kind", "color_name", "expected_hex"),
    [("ts", "cyan", "#00ffff"), ("nci", "magenta", "#ff00ff")],
)
def test_render_special_bond_color_integration(kind, color_name, expected_hex):
    g = make_graph([("*", (0.0, 0.0, 0.0)), ("*", (1.2, 0.0, 0.0))], [(0, 1)])
    svg = str(
        render(
            Molecule(graph=g),
            fog=False,
            gradient=False,
            orient=False,
            ts_bonds=[(1, 2)] if kind == "ts" else None,
            ts_color=color_name if kind == "ts" else None,
            nci_bonds=[(1, 2)] if kind == "nci" else None,
            nci_color=color_name if kind == "nci" else None,
        )
    )
    dashed = [line for line in svg.split("\n") if "stroke-dasharray" in line and "<line" in line]
    assert len(dashed) > 0
    assert any(expected_hex in line for line in dashed)


# ---------------------------------------------------------------------------
# render() — pre-built RenderConfig
# ---------------------------------------------------------------------------


def test_render_prebuilt_config_reuse(caffeine, ethanol):
    """Explicit style overrides affect output without changing the reusable base."""
    cfg = build_config("flat", atom_scale=1.3, gradient=False)
    for base in ("flat", cfg):
        result = render(caffeine, config=base, atom_scale=1.3, canvas_size=320, gradient=True, background="ivory")
        assert 'width="320"' in str(result)
        assert 'fill="#fffff0"' in str(result)
        assert "<radialGradient" in str(result)
    r2 = render(ethanol, config=cfg)
    assert str(r2).startswith("<svg")
    # Original config is not mutated by render()
    assert cfg.atom_scale == pytest.approx(1.3)
    assert cfg.canvas_size == 800
    assert cfg.background == "#ffffff"
    modes: list[tuple[bool | Literal["bands", "smooth"], int]] = [("bands", 8), ("smooth", 3), (True, 3), (False, 0)]
    for mode, stops in modes:
        svg = render(ethanol, config=cfg, gradient=mode, gradient_bands=4)
        gradients = ET.fromstring(str(svg)).findall(".//{*}radialGradient")
        assert bool(gradients) == bool(stops)
        assert all(len(gradient) == stops for gradient in gradients)
    assert cfg.gradient is False
    assert cfg.gradient_bands == 3
    cfg.gradient_bands = 1
    with pytest.raises(ValueError, match="gradient_bands"):
        render(ethanol, config=cfg)


@pytest.mark.parametrize("animated", [False, True])
@pytest.mark.parametrize("vector_input", ["config", "argument"])
def test_preparation_preserves_caller_regions_and_vectors(caffeine_cell, animated, vector_input, tmp_path):
    """Both API paths own the state that region binding and HKL orientation write."""
    cfg = build_config("flat")
    arrow = VectorArrow(vector=np.array([1.0, 0.0, 0.0]), origin=np.zeros(3))
    cfg.vectors = [arrow] if vector_input == "config" else []
    vector = [arrow] if vector_input == "argument" else None
    common: dict[str, Any] = {
        "config": cfg,
        "vector": vector,
        "axis": "110",
        "axes": False,
        "ghosts": False,
        "orient": False,
        "regions": [("1-3", "flat")],
    }
    if animated:
        render_gif(caffeine_cell, gif_rot="y", rot_frames=2, output=tmp_path / "owned.gif", **common)
    else:
        render(caffeine_cell, **common)
    assert cfg.style_regions == []
    assert len(cfg.vectors) == (1 if vector_input == "config" else 0)
    assert np.array_equal(arrow.vector, [1.0, 0.0, 0.0])
    assert np.array_equal(arrow.origin, np.zeros(3))


@pytest.mark.parametrize("decorated", [False, True])
def test_source_style_uses_covalent_ligands(decorated):
    """Preloaded NCI decoration must not change source-domain ligand selection."""
    edges: list[tuple[Any, ...]] = [(0, 1), (1, 2)]
    if decorated:
        edges.append((0, 2, {"NCI": True}))
    graph = make_graph([("Fe", (0.0, 0.0, 0.0)), ("N", (1.0, 0.0, 0.0)), ("O", (2.0, 0.0, 0.0))], edges)
    cfg = _prepare_source_style("flat", Molecule(graph), highlight="L", glow="L", regions=[("L", "flat")])
    assert cfg.highlight_groups[0].indices == [1]
    assert cfg.glow_indices == [1]
    assert cfg.style_regions[0].indices == [1]
    assert graph.has_edge(0, 2) == decorated


def test_periodic_constraints_cover_region_styles(caffeine_cell):
    base = RenderConfig(style_regions=[StyleRegion([0, 1], RenderConfig(bond_orders=True))])
    cfg = _prepare_source_style(base, caffeine_cell, bo=True)
    assert cfg.bond_orders is False
    assert all(region.config.bond_orders is False for region in cfg.style_regions)
    assert base.bond_orders is True
    assert base.style_regions[0].config.bond_orders is True


# ---------------------------------------------------------------------------
# render() — annotations
# ---------------------------------------------------------------------------


def test_render_inline_labels(tmp_path):
    source = tmp_path / "two.xyz"
    source.write_text(((STRUCTURES / "asparagine.xyz").read_text().rstrip() + "\n") * 2)
    mol = load(source, ensemble=True, auto_align=False)
    metadata = dict(mol.graph.graph)
    with patch.object(renderer, "_paint_svg", wraps=renderer._paint_svg) as painter:
        result = render(mol, labels=["1 2 d", "1 2 3 a", ["1", "Hello world"]], stereo=["point"], orient=False)
    assert str(result).startswith("<svg")
    texts = [annotation.text for annotation in painter.call_args.args[0].config.annotations]
    assert texts.count("Hello world") == 1
    assert texts.count("R") == 1  # Bind once to the primary source, before conformer composition.
    assert mol.graph.graph == metadata


def test_render_label_file():
    result = render(STRUCTURES / "sn2.out", label_file=str(STRUCTURES / "sn2_label.txt"), orient=False)
    assert str(result).startswith("<svg")


# ---------------------------------------------------------------------------
# measure()
# ---------------------------------------------------------------------------


def test_measure_all_keys(capsys):
    graph = nx.Graph()
    for node, position in zip([2, 4, 7, 9], [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)], strict=True):
        graph.add_node(node, symbol="C", position=position)
    graph.add_edges_from([(2, 4), (4, 7), (7, 9)])
    data = measure(Molecule(graph=graph))
    assert list(data) == ["distances", "angles", "dihedrals"]
    assert data["distances"] == [(2, 4, 1.0), (4, 7, 1.0), (7, 9, 1.0)]
    assert data["angles"] == [(2, 4, 7, 90.0), (4, 7, 9, 90.0)]
    assert data["dihedrals"] == [(2, 4, 7, 9, -90.0)]
    expected = (
        "Bond Distances:\n"
        "     C3 - C5     1.000Å\n"
        "     C5 - C8     1.000Å\n"
        "     C8 - C10    1.000Å\n"
        "Bond Angles:\n"
        "     C3 - C5 - C8      90.00°\n"
        "     C5 - C8 - C10     90.00°\n"
        "Dihedral Angles:\n"
        "     C3 - C5 - C8 - C10     -90.00°\n"
    )
    for modes in ("ALL", ["d", "A", "t"], ["d", "a", "TOR"], ["d", "a", "dih"]):
        print_measurements(graph, modes)
        assert capsys.readouterr().out == expected
    print_measurements(graph, [])
    assert capsys.readouterr().out == ""


def test_measure_modes_subset(caffeine):
    data = measure(caffeine, modes=["d", "a"])
    assert "distances" in data
    assert "angles" in data
    assert "dihedrals" not in data
    assert measure(caffeine, modes=[]) == {}
    assert set(measure(caffeine, modes="all").keys()) == {"distances", "angles", "dihedrals"}
    assert list(measure(caffeine, modes=["D", "tor"])) == ["distances", "dihedrals"]
    with pytest.raises(ValueError, match="Unknown measurement mode"):
        measure(caffeine, modes=["unknown"])
    assert list(measure(caffeine, modes=["t", "d"])) == ["distances", "dihedrals"]


def test_measure_distances_only(ethanol):
    data = measure(ethanol, modes=["d"])
    assert list(data.keys()) == ["distances"]
    for _, _, d in data["distances"]:
        assert 0.5 < d < 3.5


def test_measure_from_path():
    data = measure(STRUCTURES / "ethanol.xyz")
    assert "distances" in data
    assert len(data["distances"]) > 0


# ---------------------------------------------------------------------------
# render() — SVG structure checks (gradient / fog rendering modes)
# ---------------------------------------------------------------------------


def test_render_gradient_uses_defs_and_circles(caffeine):
    """Gradient mode defines radialGradient in <defs> and renders inline <circle fill=url(#...)>."""
    svg = str(render(caffeine, gradient=True, fog=True, orient=False))
    assert "<defs>" in svg
    assert "radialGradient" in svg
    assert 'fill="url(#' in svg
    assert "<use" not in svg


def test_render_fog_without_gradient_uses_circles(ethanol):
    """Fog-only mode renders individual circles, not gradient defs."""
    svg = str(render(ethanol, fog=True, gradient=False, orient=False))
    assert "<circle" in svg
    assert "<use" not in svg


# ---------------------------------------------------------------------------
# render() — remaining style params & smoke renders
# ---------------------------------------------------------------------------


def test_render_bond_orders_off(caffeine):
    assert "<svg" in str(render(caffeine, bo=False, orient=False))


def test_render_color_overrides_via_prebuilt_config(ethanol):
    """color_overrides is set on a pre-built config then passed to render()."""
    cfg = build_config("flat")  # no gradient so color appears on atoms directly
    cfg.color_overrides = {"O": "#00ff00"}
    assert "#00ff00" in str(render(ethanol, config=cfg, orient=False))


@pytest.mark.parametrize(
    ("filename", "kwargs", "expected", "requires"),
    [
        ("benzene.xyz", {"bo": True, "hy": True}, "<line", None),
        ("asparagine.xyz", {}, "<svg", None),
        ("water_mol2.mol2", {}, "<circle", None),
        ("ala_phe_ala.pdb", {}, "<circle", None),
        ("caffeine_sdf.sdf", {}, "<circle", "rdkit"),
    ],
    ids=["benzene", "asparagine", "mol2", "pdb", "sdf"],
)
def test_render_structure_smoke(filename, kwargs, expected, requires):
    if requires is not None:
        pytest.importorskip(requires, reason=f"{requires} required")
    svg = str(render(STRUCTURES / filename, orient=False, **kwargs))
    assert svg.startswith("<svg")
    assert expected in svg


@pytest.mark.filterwarnings("ignore::UserWarning:ase")
def test_render_cif_with_cell_data():
    pytest.importorskip("ase", reason="ase required")
    mol = load(STRUCTURES / "caffeine_cif.cif")
    assert isinstance(mol.cell_data, CellData)
    assert str(render(mol, orient=False)).startswith("<svg")


def test_atom_opacity_affects_atom_not_bonds(caffeine):
    """Per-atom fill opacity renders on the atom circle without dimming adjacent bonds."""
    svg = str(render(caffeine, atom_opacity={1: 0.3}, orient=False, gradient=False, fog=False, bo=False))
    assert 'opacity="0.30"' in svg
    bond_ops = re.findall(r'<(?:path|line)[^>]*stroke-opacity="([0-9.]+)"', svg)
    assert all(op != "0.30" for op in bond_ops), f"bond inherited per-atom opacity: {bond_ops}"


@pytest.mark.parametrize("spec", ["all", "*"])
def test_atom_opacity_all_fades_every_atom(caffeine, spec):
    """`all` / `*` selectors fade every (real) atom in one shot."""
    resolved = _resolve_atom_opacity(
        [(spec, 0.3)], caffeine.graph, mapping=original_index_map(caffeine.graph, real_atoms=True)
    )
    n_real = sum(1 for _, d in caffeine.graph.nodes(data=True) if d.get("symbol", "") != "*")
    assert len(resolved) == n_real
    assert all(v == pytest.approx(0.3) for v in resolved.values())


@pytest.mark.parametrize(
    "spec",
    [
        [("1-6", 0.4)],  # string range
        [([1, 2, 3, 4, 5, 6], 0.4)],  # bare 1-indexed list
        [("1-3", 0.4), ("4-6", 0.4)],  # two specs coalesce
    ],
)
def test_atom_opacity_selector_form(caffeine, spec):
    """Selector-list spec (mirroring radius_scale) resolves the same as the dict form."""
    svg = str(render(caffeine, atom_opacity=spec, orient=False, gradient=False, fog=False, bo=False))
    assert svg.count('opacity="0.40"') >= 6


def test_atom_opacity_selector_overwrites_earlier(caffeine):
    """Later selector spec overwrites earlier values for overlapping atoms."""
    resolved = _resolve_atom_opacity(
        [("1-3", 0.3), ("2", 0.7)], caffeine.graph, mapping=original_index_map(caffeine.graph, real_atoms=True)
    )
    assert resolved[0] == pytest.approx(0.3)
    assert resolved[1] == pytest.approx(0.7)
    assert resolved[2] == pytest.approx(0.3)


@pytest.mark.parametrize("spec", ["all", "*"])
def test_unbond_all_removes_every_covalent_bond(caffeine, spec):
    """``--unbond all`` (or ``*``) strips every covalent bond while keeping atoms."""
    g = copy.deepcopy(caffeine.graph)
    assert g.number_of_edges() > 0
    cfg = build_config("default")
    cfg.unbond = [spec]
    apply_bond_rules(g, cfg)
    assert g.number_of_edges() == 0
    assert g.number_of_nodes() == caffeine.graph.number_of_nodes()


@pytest.mark.parametrize("value", [-1.0, 0.25, 1.0])
def test_rendered_atom_and_bond_share_color_with_explicit_common_range(ethanol, value):
    config = RenderConfig(
        cmap_range=(-1, 1), cmap_palette="coolwarm", gradient=False, fog=False, auto_orient=False, bond_orders=False
    )
    atom_root = ET.fromstring(str(render(ethanol, cmap={1: value}, config=config)))
    bond_root = ET.fromstring(str(render(ethanol, bond_cmap={(1, 2): value}, config=config)))
    namespaces = {"svg": "http://www.w3.org/2000/svg"}
    expected = bond_color_hex(value, "coolwarm", -1, 1)
    assert any(circle.attrib.get("fill") == expected for circle in atom_root.findall(".//svg:circle", namespaces))
    assert any(line.attrib.get("stroke") == expected for line in bond_root.findall(".//svg:line", namespaces))


@pytest.mark.parametrize(
    ("configured", "requested"),
    [("none", "both"), ("atom", "bond"), ("bond", "atom"), ("both", "none"), ("none", "empty")],
)
def test_conflicting_maps_rejected_before_resolution_or_graph_mutation(ethanol, configured, requested):
    mol = ethanol.copy()
    before = list(mol.graph.edges(data=True))
    config = RenderConfig(
        atom_cmap={0: 0.2} if configured in {"atom", "both"} else None,
        bond_cmap={(0, 2): 0.5} if configured in {"bond", "both"} else None,
    )
    atom = {} if requested == "empty" else ({1: 0.2} if requested in {"atom", "both"} else None)
    bond = {} if requested == "empty" else ({(1, 3): 0.5} if requested in {"bond", "both"} else None)
    with pytest.raises(ValueError, match="Atom and bond colormaps are mutually exclusive"):
        render(mol, config=config, cmap=atom, bond_cmap=bond)
    assert list(mol.graph.edges(data=True)) == before


@pytest.mark.parametrize(
    ("source", "scene", "detect"),
    [
        ("dict", "single", True),
        ("file", "single", True),
        ("config", "single", True),
        ("config", "ensemble", True),
        ("config", "overlay", True),
        ("dict", "ensemble", False),
    ],
)
def test_explicit_missing_bond_survives_scene_preparation_without_mutating_input(tmp_path, source, scene, detect):
    graph = make_graph([("C", (-2.0, 0.0, 0.0)), ("O", (2.0, 0.0, 0.0))], ncis=[])
    mol = Molecule(graph)
    config = RenderConfig(cmap_range=(0, 1), cmap_palette="viridis", fog=False, gradient=False, auto_orient=False)
    kwargs: dict[str, Any] = {}
    if source == "config":
        config.bond_cmap = {(0, 1): 1.0}
    elif source == "file":
        path = tmp_path / "pairs.txt"
        path.write_text("1 2 1.0\n")
        kwargs["bond_cmap"] = path
    else:
        kwargs["bond_cmap"] = {(1, 2): 1.0}
    if scene == "ensemble":
        positions = np.array([[[-2.0, 0, 0], [2.0, 0, 0]], [[-2.0, 1, 0], [2.0, 1, 0]]])
        mol.ensemble = EnsembleFrames(positions, [None, None], [None, None])
    elif scene == "overlay":
        kwargs.update(overlay=mol.copy(), auto_align=False)
    svg = str(render(mol, config=config, nci=detect, **kwargs))
    expected = bond_color_hex(1, "viridis", 0, 1)
    root = ET.fromstring(svg)
    dotted = [el for el in root.iter() if "stroke-dasharray" in el.attrib]
    assert len(dotted) == 1  # No uncoloured copies on other conformers.
    assert dotted[0].get("stroke") == expected
    assert not graph.edges
    assert graph.graph["ncis"] == []


@pytest.mark.parametrize("target", ["atom", "bond"])
def test_render_rejects_nonfinite_colormap_values(ethanol, target):
    kwargs: dict[str, Any] = {"cmap": {1: float("nan")}} if target == "atom" else {"bond_cmap": {(1, 2): float("nan")}}
    with pytest.raises(ValueError, match="Colormap scalar values must be finite"):
        render(ethanol, **kwargs)


def test_core_config_dummy_interlock_and_selector_edge_cases(ethanol, caffeine_cell, tmp_path):
    """Edge cases for hy=False, named colors, atom bounds, NCI dummies, crystal/pore, and GIF helpers."""
    # 1. hy=False hides C-H hydrogens (even on auto_hide_h=False presets like vdw)
    n_circles_false = len(ET.fromstring(str(render(ethanol, hy=False, orient=False))).findall(".//{*}circle"))
    n_circles_true = len(ET.fromstring(str(render(ethanol, hy=True, orient=False))).findall(".//{*}circle"))
    assert n_circles_false < n_circles_true

    # 2. Named colors in color_overrides and cmap_unlabeled do not crash; load_config preserves default C
    assert "C" in load_config({"color_overrides": {"N": "blue"}})["color_overrides"]
    assert "<svg" in str(render(ethanol, config=RenderConfig(color_overrides={"C": "red"}), orient=False))
    assert "<svg" in str(render(ethanol, config=RenderConfig(cmap_unlabeled="white"), cmap={1: 0.5}, orient=False))

    # 3. Unfiltered out-of-range / 0-indexed atom inputs raise ValueError
    with pytest.raises(ValueError, match="valid range"):
        render(ethanol, cmap={0: 1.0}, orient=False)
    with pytest.raises(ValueError, match="valid range"):
        render(ethanol, highlight=[999], orient=False)

    # 4. orient=True works on periodic crystals & axis arrows respect axis_width_scale
    assert str(render(caffeine_cell, orient=True)) != str(render(caffeine_cell, orient=False))
    cfg_ax = build_config("default", cell_width=8.0)
    cfg_ax.axis_width_scale = 2.5
    _apply_cell_config(
        caffeine_cell.copy(), cfg_ax, SceneState(), axes=True, axis=None, supercell=(1, 1, 1), ghosts=False
    )
    assert any(v.is_axis and v.width == pytest.approx(20.0) for v in cfg_ax.vectors)

    # 5. NCI '*' dummy nodes do not crash hull='rings' or break overlay align_atoms
    g_ring = load(STRUCTURES / "benzene.xyz").graph.copy()
    g_ring.graph.pop("aromatic_rings", None)
    g_ring.add_node(99, symbol="*", position=(0.0, 0.0, 1.5))
    rings = resolve_hull_rings(g_ring)
    assert len(rings) == 1
    assert 99 not in rings[0]
    g_ref = ethanol.graph.copy()
    g_mob = ethanol.graph.copy()
    g_ref.add_node(99, symbol="*", position=(5.0, 5.0, 5.0))
    assert overlay_align(g_ref, g_mob, align_atoms=[0, 1, 2]).shape == (g_mob.number_of_nodes(), 3)

    # 6. Empty graph with haptic=True does not crash
    apply_bond_rules(nx.Graph(), RenderConfig(haptic=True))

    # 7. _build_metal_net finds linker paths even when a shorter metal-metal path exists
    cg = nx.Graph([(0, 2), (2, 1), (0, 3), (3, 4), (4, 1)])
    g_m = make_graph([(s, (float(n), 0.0, 0.0)) for n, s in enumerate(("Fe", "Fe", "Fe", "C", "C"))])
    cr = _CoarseResult(graph=cg, cluster_atoms={n: [n] for n in range(5)}, coarse_pos={})
    net = _build_metal_net(cg, cr, g_m)
    assert net is not None
    assert net.has_edge(0, 1)

    # 8. Cell-less QE input returns lattice=None; padded single selector works; all_bond_angles enforces i < k
    qe = tmp_path / "mol.in"
    qe.write_text("&SYSTEM\n ibrav=0\n/\nATOMIC_SPECIES\n H 1.0 H.UPF\nATOMIC_POSITIONS (angstrom)\n H 0 0 0\n")
    atoms_qe, lat_qe, _ = parse_qe_input(str(qe))
    assert len(atoms_qe) == 1
    assert lat_qe is None
    assert resolve_atom_indices(" C ", ethanol.graph) == resolve_atom_indices("C", ethanol.graph)
    g_ang = make_graph([("H", (1.0, 0.0, 0.0)), ("O", (0.0, 0.0, 0.0)), ("H", (0.0, 1.0, 0.0))], [(1, 2), (1, 0)])
    assert all(i < k for i, _, k, _ in all_bond_angles(g_ang))

    # 9. GIF & ensemble validation rejects invalid params loudly
    with pytest.raises(ValueError, match="gif_fps"):
        render_gif(ethanol, gif_rot="y", gif_fps=0, output=tmp_path / "x.gif")
    with pytest.raises(ValueError, match="rot_frames"):
        render_gif(ethanol, gif_rot="y", rot_frames=0, output=tmp_path / "x.gif")
    with pytest.raises(ValueError, match="diffuse_bonds"):
        diffuse_frames(ethanol.graph, bonds="none")
    with pytest.raises(ValueError, match="Unknown ensemble_color"):
        _resolve_ensemble_colors("not_a_palette", 3)


def test_pr208_p0_edge_cases(ethanol, tmp_path):
    """Regression coverage for P0 validation & geometry edge cases."""
    # 1. overlay align_atoms requires >= 3 atoms
    with pytest.raises(ValueError, match="at least 3"):
        overlay_align(ethanol.graph, ethanol.graph, align_atoms=[0, 1])

    # 2. _merge_onto_default handles None colors/color_overrides safely
    merged = _merge_onto_default({"colors": None, "color_overrides": {"N": "#0000ff"}})
    assert merged["color_overrides"]["N"] == "#0000ff"

    # 3. check_atom rejects "*" dummy nodes and counts only real atoms
    g_dum = make_graph([("C", (0.0, 0.0, 0.0)), ("*", (1.0, 0.0, 0.0))])
    with pytest.raises(ValueError, match="1 atoms"):
        check_atom(2, g_dum, None)

    # 4. interlock ignores zero-radius (hidden) spheres
    centers = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=float)
    radii = np.array([1.0, 0.0, 1.0], dtype=float)
    assert compute_interlock_polygons(centers, radii) == [None, None, None]

    # 5. resolve_source_indices / anchor rejects out-of-range numeric strings just like lists
    with pytest.raises(ValueError, match="Atom index 999"):
        resolve_source_indices("999", ethanol.graph, what="anchor", mapping=None)
    with pytest.raises(ValueError, match="Atom index 999"):
        render_gif(ethanol, gif_diffuse=True, anchor="999", output=tmp_path / "bad.gif")


def test_ring_seeds_samples_both_structures_uniformly_with_bounded_memory():
    """_ring_seeds samples both molecules before pairing so 64x64 rings cover both sides in O(1) memory."""

    def _grid_rings(n_rings: int, z_shift: float) -> tuple[nx.Graph, np.ndarray, list[int]]:
        g = nx.Graph()
        pts: list[list[float]] = []
        rings: list[list[int]] = []
        idx = 0
        angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        for r in range(n_rings):
            cx, cy = (r % 8) * 5.0, (r // 8) * 5.0
            ring_nodes = []
            for a in angles:
                g.add_node(idx, symbol="C")
                pts.append([cx + 1.4 * float(np.cos(a)), cy + 1.4 * float(np.sin(a)), z_shift])
                ring_nodes.append(idx)
                idx += 1
            rings.append(ring_nodes)
        g.graph["rings"] = rings
        return g, np.asarray(pts, dtype=float), list(range(idx))

    # 64 x 64 rings: previously stride=4096/64=64 hit (f1[i], f2[0]) for every pair!
    g1, p1, n1 = _grid_rings(64, 0.0)
    g2, p2, n2 = _grid_rings(64, 10.0)
    seeds = _ring_seeds(g1, g2, p1, p2, n1, n2)
    assert len(seeds) == 128  # 64 pairs * 2 normal signs
    offsets = {tuple(np.round(s.mean(axis=0), 2)) for s in seeds[::2]}
    xs = {o[0] for o in offsets}
    ys = {o[1] for o in offsets}
    assert min(xs) < -10.0
    assert max(xs) > 10.0
    assert min(ys) < -10.0
    assert max(ys) > 10.0

    # Peak traced memory must stay tiny even at 256 x 256 rings (65,536 raw combinations never built).
    g1_big, p1_big, n1_big = _grid_rings(256, 0.0)
    g2_big, p2_big, n2_big = _grid_rings(256, 10.0)
    tracemalloc.start()
    try:
        seeds_big = _ring_seeds(g1_big, g2_big, p1_big, p2_big, n1_big, n2_big)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(seeds_big) == 128
    assert peak_bytes < 10_000_000  # <10 MB (vs >32 MB for Cartesian allocation)


def test_greedy_nn_exact_parity_and_subcubic_on_translated_clouds():
    """_greedy_nn matches brute-force greedy pairing and avoids cubic slowdown on translated point sets."""
    rng = np.random.default_rng(7)
    ref = rng.normal(size=(30, 3))
    mob = ref + np.array([50.0, 0.0, 0.0])

    # Brute-force oracle for exact pairing and RMSD parity (including tiered matching).
    ref_tier = np.array(["O" if i < 6 else "C" for i in range(len(ref))])
    mob_tier = np.array(["O" if i < 6 else "C" for i in range(len(mob))])
    pr, pm, rmsd = _greedy_nn(ref, mob, tiers=[(ref_tier, mob_tier)])

    dist = np.linalg.norm(ref[:, None, :] - mob[None, :, :], axis=-1)
    exp_pr: list[int] = []
    exp_pm: list[int] = []
    exp_sq = 0.0
    for mask in (ref_tier[:, None] == mob_tier[None, :], np.ones_like(dist, dtype=bool)):
        elig = np.where(mask, dist, np.inf)
        while len(exp_pr) < len(ref):
            idx = int(np.argmin(elig))
            i, j = divmod(idx, len(mob))
            d = elig[i, j]
            if not np.isfinite(d):
                break
            exp_pr.append(i)
            exp_pm.append(j)
            exp_sq += float(d) ** 2
            dist[i, :] = np.inf
            dist[:, j] = np.inf
            elig[i, :] = np.inf
            elig[:, j] = np.inf
    assert pr == exp_pr
    assert pm == exp_pm
    assert rmsd == pytest.approx(float(np.sqrt(exp_sq / len(exp_pr))), rel=1e-12)

    # Larger translated point cloud (N=400): O(N^2 log N) finishes cleanly in well under a second.
    ref_big = rng.normal(size=(400, 3))
    mob_big = ref_big + np.array([80.0, 0.0, 0.0])
    pr_big, pm_big, rmsd_big = _greedy_nn(ref_big, mob_big)
    assert len(pr_big) == 400
    assert len(set(pm_big)) == 400
    assert np.isfinite(rmsd_big)


def test_option_groups_scene_state_element_style_and_single_config_load(ethanol, tmp_path, monkeypatch):
    """Verify option-group parity, SceneState separation, ElementStyle decoupling, and single config load."""
    # 1. Option groups match render() and render_gif() parameter contracts exactly.
    render_params = inspect.signature(api.render).parameters
    gif_params = inspect.signature(api.render_gif).parameters
    build_params = inspect.signature(build_config).parameters
    for cls in (StyleOptions, ProteinOptions, SurfaceOptions, CellOptions):
        for f in fields(cls):
            assert f.name in render_params
            assert f.name in gif_params
            assert render_params[f.name].default == gif_params[f.name].default
    assert set(StyleOptions().build_config_kwargs()) <= set(build_params)
    default_ns = {name: p.default for name, p in render_params.items() if p.default is not inspect.Parameter.empty}
    assert HullOptions.from_namespace(default_ns) == HullOptions()

    # 2. Runtime SceneState fields do not exist on RenderConfig and are rejected in JSON presets.
    assert {f.name for f in fields(SceneState)}.isdisjoint({f.name for f in fields(RenderConfig)})
    for key in ("protein_data", "mo_contours", "cell_data", "mol_surfaces"):
        with pytest.raises(ValueError, match="Unrecognized config key"):
            build_config({key: None})

    # 3. Bound graph appearance holds frozen ElementStyle rather than RenderConfig.
    g = ethanol.graph.copy()
    cfg_def = build_config("default")
    capture_hydrogen_visibility(g, cfg_def)
    bind_appearance(g, cfg_def)
    assert isinstance(g.nodes[0][ATOM_APPEARANCE].style, ElementStyle)
    assert isinstance(next(iter(g.edges.values()))[BOND_APPEARANCE].config, ElementStyle)

    # 4. Rendering a protein with a JSON config file loads that file strictly once.
    preset_path = tmp_path / "prot_preset.json"
    preset_path.write_text(json.dumps({"protein_color": "steelblue", "protein_style": "cartoon"}))
    load_calls = 0
    orig_load = cfg_mod.load_config

    def _counting_load(name_or_path, *, merge_defaults=True):
        nonlocal load_calls
        if isinstance(name_or_path, str) and name_or_path == str(preset_path):
            load_calls += 1
        return orig_load(name_or_path, merge_defaults=merge_defaults)

    monkeypatch.setattr(cfg_mod, "load_config", _counting_load)
    monkeypatch.setattr(api, "load_config", _counting_load)
    assert "<svg" in str(render(STRUCTURES / "7rpz.pdb", config=str(preset_path), canvas_size=200))
    assert load_calls == 1


def test_stereocenter_hydrogens_ignores_nci_edges():
    """_stereocenter_hydrogens preserves aromatic_rings when NCI/TS edges are added."""
    ga = make_graph(
        [
            ("C", (0.0, 0.0, 0.0)),
            ("C", (1.4, 0.0, 0.0)),
            ("C", (0.7, 1.2, 0.0)),
            ("H", (-0.8, -0.7, 0.0)),
            ("Fe", (0.0, 0.0, 2.0)),
            ("O", (2.5, 0.0, 0.0)),
            ("N", (0.7, 2.4, 0.0)),
        ],
        [(0, 1), (1, 2), (2, 0), (0, 3), (0, 4), (1, 5), (2, 6)],
    )
    ga.graph["aromatic_rings"] = [[0, 1, 2]]
    base_h = _stereocenter_hydrogens(ga)
    ga.add_edge(5, 6, NCI=True)
    assert _stereocenter_hydrogens(ga) == base_h


def test_render_accepts_flexible_bond_pair_and_rule_specs(ethanol):
    """ts_bonds, nci_bonds, bond, and unbond accept strings, single pairs, and sequences."""
    svg_str = str(render(ethanol, ts_bonds="1-2", nci_bonds="2-3", orient=False, gradient=False, canvas_size=200))
    svg_tup = str(render(ethanol, ts_bonds=[(1, 2)], nci_bonds=[(2, 3)], orient=False, gradient=False, canvas_size=200))
    svg_single = str(render(ethanol, ts_bonds=(1, 2), nci_bonds=["2-3"], orient=False, gradient=False, canvas_size=200))
    assert svg_str == svg_tup == svg_single

    svg_unbond_str = str(render(ethanol, unbond="1-2", bond="2-3", orient=False, gradient=False, canvas_size=200))
    svg_unbond_list = str(render(ethanol, unbond=["1-2"], bond=["2-3"], orient=False, gradient=False, canvas_size=200))
    svg_unbond_tup = str(render(ethanol, unbond=(1, 2), bond=[(2, 3)], orient=False, gradient=False, canvas_size=200))
    assert svg_unbond_str == svg_unbond_list == svg_unbond_tup
