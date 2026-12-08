from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from xyzrender import SVGResult, load, render, renderer
from xyzrender.api import EnsembleFrames
from xyzrender.ensemble import align, merge_graphs
from xyzrender.merge import _Z_NUDGE
from xyzrender.scene import _filter_molecule_atoms

if TYPE_CHECKING:
    from pathlib import Path


def _write_multiframe_xyz(path: Path, frames: list[list[tuple[str, tuple[float, float, float]]]]) -> None:
    lines: list[str] = []
    for frame in frames:
        lines.append(f"{len(frame)}\n")
        lines.append("test frame\n")
        for sym, (x, y, z) in frame:
            lines.append(f"{sym:<3} {x:15.8f} {y:15.8f} {z:15.8f}\n")
    path.write_text("".join(lines))


def _make_traj(tmp_path: Path) -> Path:
    frames = [
        [("H", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.0))],
        [("H", (0.1, 0.0, 0.0)), ("O", (0.0, 0.1, 1.0))],
        [("H", (-0.1, 0.0, 0.0)), ("O", (0.0, -0.1, 1.0))],
    ]
    xyz_path = tmp_path / "traj.xyz"
    _write_multiframe_xyz(xyz_path, frames)
    return xyz_path


@pytest.mark.parametrize("animated", [False, True])
def test_render_nci_selection_preserves_rebuilt_topology(tmp_path, monkeypatch, animated):
    from xyzrender import render_gif
    from xyzrender.types import RenderConfig, StyleRegion

    trajectory = tmp_path / "changing.xyz"
    _write_multiframe_xyz(
        trajectory,
        [
            [("N", (0, 0, 0)), ("N", (1.10, 0, 0))],
            [("N", (0, 0, 0)), ("N", (4.0, 0, 0))],
        ],
    )
    mol = load(trajectory, ensemble=True, rebuild=True)
    assert mol.ensemble is not None
    assert mol.ensemble.conformer_graphs is not None
    before = [list(graph.edges(data="bond_order")) for graph in mol.ensemble.conformer_graphs]
    assert before == [[(0, 1, 3.0)], []]
    assert mol.graph.edges[0, 1]["bond_order"] == 3.0
    config = RenderConfig(style_regions=[StyleRegion(indices=[0, 1], config=RenderConfig(bond_orders=True))])
    captured = {}

    def capture(scene, *args, **kwargs):
        captured["graph"] = scene.model.graph if animated else scene
        captured["config"] = scene.config if animated else args[0]
        return scene

    if animated:
        monkeypatch.setattr("xyzrender.gif._render_rotation_gif", capture)
        render_gif(mol, config=config, bo=True, gif_rot="y", detect_nci="hb", output=tmp_path / "ensemble.gif")
    else:
        monkeypatch.setattr("xyzrender.renderer.drawing_scene", capture)
        monkeypatch.setattr("xyzrender.renderer._paint_svg", lambda _scene: "<svg />")
        render(mol, config=config, bo=True, detect_nci="hb", orient=False)
    covalent = [(i, j, data["bond_order"]) for i, j, data in captured["graph"].edges(data=True) if not data.get("NCI")]
    assert covalent == [(0, 1, 3.0)]
    assert not captured["config"].bond_orders
    assert not captured["config"].style_regions[0].config.bond_orders
    assert config.bond_orders
    assert config.style_regions[0].config.bond_orders
    assert [list(graph.edges(data="bond_order")) for graph in mol.ensemble.conformer_graphs] == before


def _make_triatomic_traj(tmp_path: Path) -> Path:
    frames = [
        [("C", (0.0, 0.0, 0.0)), ("H", (1.0, 0.0, 0.0)), ("H", (0.0, 1.0, 0.0))],
        [("C", (0.1, 0.0, 0.0)), ("H", (1.1, 0.1, 0.0)), ("H", (0.1, 1.0, 0.1))],
        [("C", (-0.1, 0.0, 0.0)), ("H", (0.9, -0.1, 0.0)), ("H", (-0.1, 1.0, -0.1))],
    ]
    xyz_path = tmp_path / "triatomic_traj.xyz"
    _write_multiframe_xyz(xyz_path, frames)
    return xyz_path


# ---------------------------------------------------------------------------
# EnsembleFrames structure
# ---------------------------------------------------------------------------


def test_build_ensemble_molecule(tmp_path: Path) -> None:
    xyz_path = _make_traj(tmp_path)
    mol = load(xyz_path, ensemble=True)

    assert mol.graph.number_of_nodes() == 2
    assert mol.graph.number_of_edges() == 1
    assert all("overlay" not in data for _, data in mol.graph.nodes(data=True))

    assert mol.ensemble is not None
    ens = mol.ensemble
    assert isinstance(ens, EnsembleFrames)
    assert ens.reference_idx == 0
    assert ens.positions.shape == (3, 2, 3)
    assert len(ens.colors) == 3
    assert len(ens.opacities) == 3

    # Default: spectral palette → non-None hex per conformer
    assert all(c is not None and c.startswith("#") for c in ens.colors)


def test_ensemble_analysis_reference_has_its_own_frame_and_geometry(tmp_path):
    import copy
    from unittest.mock import patch

    import numpy as np

    path = _make_triatomic_traj(tmp_path)
    original = load(path)
    graph = copy.deepcopy(original.graph)
    shift = np.array([7.0, 0.0, 0.0])
    for node in graph:
        graph.nodes[node]["position"] = tuple(np.array(graph.nodes[node]["position"]) + shift)
    graph.edges[0, 1]["TS"] = True
    with patch("xyzrender.readers.load_ts_molecule", return_value=(graph, [])) as analysis:
        mol = load(path, ensemble=True, ts_detect=True, ts_frame=2, reference_frame=1, max_frames=2, auto_align=False)

    assert analysis.call_count == 1
    assert analysis.call_args.args[0] == path
    assert analysis.call_args.kwargs["ts_frame"] == 2
    assert mol.ensemble is not None
    assert mol.ensemble.reference_idx == 1
    assert len(mol.ensemble._sources) == 2
    assert mol.graph.edges[0, 1]["TS"]
    np.testing.assert_array_equal(mol.ensemble.positions[1], [data["position"] for _, data in graph.nodes(data=True)])
    np.testing.assert_array_equal(
        mol.ensemble.positions[0], [data["position"] for _, data in original.graph.nodes(data=True)]
    )


def test_load_ensemble_detects_ncis_for_each_conformer() -> None:
    mol = load(
        "examples/structures/bimp.v000.xyz",
        ensemble=True,
        max_frames=2,
        nci_detect=True,
    )
    assert mol.ensemble is not None
    assert mol.ensemble.conformer_graphs is not None

    nci_types = [
        {data["nci_type"] for *_edge, data in graph.edges(data=True) if data.get("NCI")}
        for graph in mol.ensemble.conformer_graphs
    ]
    assert "hbond" not in nci_types[0]
    assert "hbond" in nci_types[1]

    merged = merge_graphs(
        mol.graph,
        mol.ensemble.positions,
        conformer_graphs=mol.ensemble.conformer_graphs,
        z_nudge=False,
    )
    assert all(
        any(data.get("NCI") and data.get("molecule_index") == frame_idx for *_edge, data in merged.edges(data=True))
        for frame_idx in range(2)
    )


def test_rebuilt_ensemble_nci_centroids_use_aligned_positions() -> None:
    import numpy as np

    mol = load(
        "examples/structures/bimp.v000.xyz",
        ensemble=True,
        max_frames=2,
        rebuild=True,
        nci_detect=True,
    )
    assert mol.ensemble is not None
    assert mol.ensemble.conformer_graphs is not None

    for frame_idx, graph in enumerate(mol.ensemble.conformer_graphs):
        for centroid, sites in graph.graph.get("nci_centroid_sites", {}).items():
            expected = mol.ensemble.positions[frame_idx][list(sites)].mean(axis=0)
            assert np.allclose(graph.nodes[centroid]["position"], expected)


def test_rebuilt_ensemble_detects_ncis_on_supplied_reference() -> None:
    path = "examples/structures/bimp.v000.xyz"
    mol = load(
        path,
        ensemble=True,
        max_frames=2,
        rebuild=True,
        nci_detect=True,
        reference_mol=load(path),
    )
    assert mol.ensemble is not None
    assert mol.ensemble.conformer_graphs is not None
    reference_graph = mol.ensemble.conformer_graphs[mol.ensemble.reference_idx]
    assert any(data.get("NCI") for *_edge, data in reference_graph.edges(data=True))


def test_load_ensemble_filters_detected_nci_types():
    mol = load(
        "examples/structures/bimp.v000.xyz",
        ensemble=True,
        max_frames=2,
        nci_detect=["hb"],
    )

    nci_types = {data["nci_type"] for *_edge, data in mol.graph.edges(data=True) if data.get("NCI")}
    assert nci_types == {"hbond_bifurcated"}
    assert mol.ensemble is not None
    assert mol.ensemble.conformer_graphs is not None
    for graph in mol.ensemble.conformer_graphs:
        frame_types = {data["nci_type"] for *_edge, data in graph.edges(data=True) if data.get("NCI")}
        assert frame_types <= {"hbond", "hbond_bifurcated", "hb_pi"}


def test_render_ensemble_filters_ncis_per_conformer_without_mutation():
    from unittest.mock import patch

    mol = load("examples/structures/bimp.v000.xyz", ensemble=True, max_frames=2)

    with (
        patch("xyzrender.renderer.drawing_scene", wraps=renderer.drawing_scene) as drawing,
        patch("xyzrender.renderer._paint_svg", return_value="<svg />"),
    ):
        render(mol, detect_nci=["hb"], orient=False)

    rendered_graph = drawing.call_args.args[0]
    nci_types = {data["nci_type"] for *_edge, data in rendered_graph.edges(data=True) if data.get("NCI")}
    assert nci_types <= {"hbond", "hbond_bifurcated", "hb_pi"}
    assert nci_types
    assert any(
        data.get("molecule_index") == 1 and data.get("nci_type") == "hbond"
        for *_edge, data in rendered_graph.edges(data=True)
    )
    assert mol.ensemble is not None
    assert mol.ensemble.conformer_graphs is None
    assert not any(data.get("NCI") for *_edge, data in mol.graph.edges(data=True))


def test_render_gif_ensemble_filters_ncis_per_conformer(tmp_path):
    from unittest.mock import patch

    from xyzrender import render_gif

    mol = load("examples/structures/bimp.v000.xyz", ensemble=True, max_frames=2)

    with patch("xyzrender.gif._render_rotation_gif") as mock_render:
        render_gif(mol, gif_rot="y", detect_nci=["hb"], output=tmp_path / "ensemble.gif")

    rendered_graph = mock_render.call_args.args[0].model.graph
    nci_types = {data["nci_type"] for *_edge, data in rendered_graph.edges(data=True) if data.get("NCI")}
    assert nci_types <= {"hbond", "hbond_bifurcated", "hb_pi"}
    assert nci_types
    assert any(
        data.get("molecule_index") == 1 and data.get("nci_type") == "hbond"
        for *_edge, data in rendered_graph.edges(data=True)
    )


def test_ensemble_opacity(tmp_path: Path) -> None:
    xyz_path = _make_traj(tmp_path)
    mol = load(xyz_path, ensemble=True, ensemble_opacity=0.4)
    ens = mol.ensemble
    assert ens is not None

    assert ens.opacities[ens.reference_idx] is None
    for i, op in enumerate(ens.opacities):
        if i != ens.reference_idx:
            assert op == 0.4


def test_ensemble_no_align_preserves_raw_positions(tmp_path: Path) -> None:
    """auto_align=False uses each frame's raw coordinates — no Kabsch."""
    xyz_path = _make_traj(tmp_path)
    mol = load(xyz_path, ensemble=True, auto_align=False)
    ens = mol.ensemble
    assert ens is not None

    import numpy as np

    from xyzrender.readers import load_trajectory_frames

    raw = load_trajectory_frames(xyz_path)
    for fi, fr in enumerate(raw):
        expected = np.array(fr["positions"], dtype=float)
        assert np.allclose(ens.positions[fi], expected)


def test_ensemble_palette_colors(tmp_path: Path) -> None:
    """Explicit palette → non-None hex colors for all conformers."""
    xyz_path = _make_traj(tmp_path)
    mol = load(xyz_path, ensemble=True, ensemble_color="viridis")
    ens = mol.ensemble
    assert ens is not None

    assert all(c is not None and c.startswith("#") for c in ens.colors)


def test_ensemble_cpk_colors(tmp_path: Path) -> None:
    """'cpk' → no palette override; all conformer colors None (CPK atom colours)."""
    xyz_path = _make_traj(tmp_path)
    mol = load(xyz_path, ensemble=True, ensemble_color="cpk")
    ens = mol.ensemble
    assert ens is not None

    assert all(c is None for c in ens.colors)


def test_ensemble_single_color_expanded(tmp_path: Path) -> None:
    xyz_path = _make_traj(tmp_path)
    mol = load(xyz_path, ensemble=True, ensemble_color="#FF0000")
    ens = mol.ensemble
    assert ens is not None

    assert all(c == "#ff0000" for c in ens.colors)


def test_ensemble_reference_frame_nonzero(tmp_path: Path) -> None:
    """Selected reference keeps its pose, styling and owned aromatic metadata."""
    import copy

    import numpy as np
    from xyzgraph import read_xyz_file

    atoms = read_xyz_file("examples/structures/benzene.xyz")
    frames = [[(symbol, (x + shift, y, z)) for symbol, (x, y, z) in atoms] for shift in (0.0, 0.1, 0.2)]
    xyz_path = tmp_path / "aromatic_frames.xyz"
    _write_multiframe_xyz(xyz_path, frames)
    mol = load(
        xyz_path,
        ensemble=True,
        reference_frame=1,
        rebuild=True,
        ensemble_color="#ff0000",
        ensemble_opacity=0.35,
    )
    ens = mol.ensemble
    assert ens is not None
    assert ens.reference_idx == 1
    np.testing.assert_allclose(ens.positions[1], [position for _, position in frames[1]], atol=1e-8, rtol=0)
    assert ens.conformer_graphs is not None
    rings_before = [copy.deepcopy(graph.graph["aromatic_rings"]) for graph in ens.conformer_graphs]
    assert all(rings_before)
    for idx, graph in enumerate(ens.conformer_graphs):
        graph.graph["metadata"]["frame"] = idx

    merged = merge_graphs(
        mol.graph,
        ens.positions,
        conformer_colors=ens.colors,
        conformer_opacities=ens.opacities,
        conformer_graphs=ens.conformer_graphs,
        _reference_idx=ens.reference_idx,
    )

    assert merged.graph["metadata"]["frame"] == 1
    assert merged.graph["metadata"] is not ens.conformer_graphs[1].graph["metadata"]
    assert len(merged.graph["aromatic_rings"]) == sum(len(rings) for rings in rings_before)
    assert [graph.graph["aromatic_rings"] for graph in ens.conformer_graphs] == rings_before
    for idx in range(len(frames)):
        nodes = [data for _, data in merged.nodes(data=True) if data["frame_index"] == idx]
        if idx == ens.reference_idx:
            assert all(data["molecule_index"] == 0 for data in nodes)
            assert list(merged)[: len(atoms)] == list(mol.graph)
            assert all("structure_color" not in data and "structure_opacity" not in data for data in nodes)
            np.testing.assert_allclose([data["position"] for data in nodes], ens.positions[idx], atol=1e-12)
        else:
            assert all(data["structure_color"] == "#ff0000" and data["structure_opacity"] == 0.35 for data in nodes)
            assert all(data["position"][2] < ens.positions[idx][atom, 2] for atom, data in enumerate(nodes))


# ---------------------------------------------------------------------------
# merge_graphs
# ---------------------------------------------------------------------------


def test_merge_graphs_structure(tmp_path: Path) -> None:
    xyz_path = _make_traj(tmp_path)
    mol = load(xyz_path, ensemble=True, ensemble_color="viridis")
    ens = mol.ensemble
    assert ens is not None

    g = merge_graphs(mol.graph, ens.positions, conformer_colors=ens.colors)

    assert g.number_of_nodes() == 6  # 3 conformers x 2 atoms
    assert g.number_of_edges() == 3  # one bond per conformer

    # Every edge connects two atoms with the same molecule_index
    for i, j, d in g.edges(data=True):
        assert g.nodes[i]["molecule_index"] == g.nodes[j]["molecule_index"] == d["molecule_index"]

    # With palette: reference atoms get no structure_color; non-reference atoms do
    ref = [n for n in g.nodes() if g.nodes[n]["molecule_index"] == 0]
    non_ref = [n for n in g.nodes() if g.nodes[n]["molecule_index"] > 0]
    assert all("structure_color" not in g.nodes[n] for n in ref)
    assert all(g.nodes[n].get("structure_color", "").startswith("#") for n in non_ref)


def test_merge_graphs_preserves_each_conformers_nci_centroids() -> None:
    import networkx as nx
    import numpy as np

    def _frame_graph(nci_type: str, centroid_x: float) -> nx.Graph:
        graph = nx.Graph()
        graph.add_node(0, symbol="C", position=(0.0, 0.0, 0.0))
        graph.add_node(1, symbol="C", position=(2.0, 0.0, 0.0))
        graph.add_node(2, symbol="*", position=(centroid_x, 0.0, 0.0))
        graph.add_edge(0, 2, NCI=True, nci_type=nci_type)
        graph.add_edge(2, 1, NCI=True, nci_type=nci_type)
        graph.graph["nci_centroid"] = [2]
        graph.graph["nci_centroid_sites"] = {2: (0, 1)}
        return graph

    frame_graphs = [_frame_graph("pi_frame_0", 1.0), _frame_graph("pi_frame_1", 2.0)]
    positions = np.array(
        [
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        ]
    )

    merged = merge_graphs(
        frame_graphs[1],
        positions,
        conformer_opacities=[None, 0.25],
        conformer_graphs=frame_graphs,
        z_nudge=False,
    )

    for frame_idx, expected_type in enumerate(("pi_frame_0", "pi_frame_1")):
        centroids = [
            node
            for node, data in merged.nodes(data=True)
            if data.get("molecule_index") == frame_idx and data.get("symbol") == "*"
        ]
        assert len(centroids) == 1
        expected_opacity = None if frame_idx == 0 else 0.25
        assert merged.nodes[centroids[0]].get("structure_opacity") == expected_opacity
        nci_types = {
            data["nci_type"]
            for *_edge, data in merged.edges(data=True)
            if data.get("molecule_index") == frame_idx and data.get("NCI")
        }
        assert nci_types == {expected_type}


def test_merge_graphs_cpk_no_structure_color(tmp_path: Path) -> None:
    """'cpk': merge_graphs sets no structure_color override — renderer falls back to CPK."""
    xyz_path = _make_traj(tmp_path)
    mol = load(xyz_path, ensemble=True, ensemble_color="cpk")
    ens = mol.ensemble
    assert ens is not None

    g = merge_graphs(mol.graph, ens.positions, conformer_colors=ens.colors)
    assert all("structure_color" not in g.nodes[n] for n in g.nodes())


def test_merge_graphs_bond_color_override(tmp_path: Path) -> None:
    xyz_path = _make_traj(tmp_path)
    mol = load(xyz_path, ensemble=True, ensemble_color="#FF0000")
    ens = mol.ensemble
    assert ens is not None

    g = merge_graphs(mol.graph, ens.positions, conformer_colors=ens.colors)
    non_ref_edges = [d for _, _, d in g.edges(data=True) if d["molecule_index"] > 0]
    assert all(d.get("bond_color_override", "").startswith("#") for d in non_ref_edges)
    ref_edges = [d for _, _, d in g.edges(data=True) if d["molecule_index"] == 0]
    assert all("bond_color_override" not in d for d in ref_edges)


def test_merge_graphs_z_nudge(tmp_path: Path) -> None:
    """z_nudge=True offsets conformer z-coords; z_nudge=False leaves them exact."""
    xyz_path = _make_traj(tmp_path)
    mol = load(xyz_path, ensemble=True)
    ens = mol.ensemble
    assert ens is not None

    g_nudge = merge_graphs(mol.graph, ens.positions, z_nudge=True)
    g_flat = merge_graphs(mol.graph, ens.positions, z_nudge=False)

    for n in g_nudge.nodes():
        conf_idx = g_nudge.nodes[n]["molecule_index"]
        z_nudge_val = g_nudge.nodes[n]["position"][2]
        z_flat_val = g_flat.nodes[n]["position"][2]
        if conf_idx == 0:
            assert z_nudge_val == pytest.approx(z_flat_val)
        else:
            assert z_nudge_val == pytest.approx(z_flat_val + conf_idx * _Z_NUDGE)


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------


def test_ensemble_render_produces_svg(tmp_path: Path) -> None:
    xyz_path = _make_traj(tmp_path)
    mol = load(xyz_path, ensemble=True, ensemble_color="spectral", ensemble_opacity=0.5)
    result = render(mol, output=tmp_path / "out.svg")
    assert isinstance(result, SVGResult)
    assert "<svg" in (tmp_path / "out.svg").read_text()


def test_ensemble_rotation_gif_preserves_per_conformer_ncis(tmp_path: Path) -> None:
    from unittest.mock import patch

    from xyzrender import render_gif

    mol = load(
        "examples/structures/bimp.v000.xyz",
        ensemble=True,
        max_frames=2,
        nci_detect=True,
    )

    with patch("xyzrender.gif._render_rotation_gif") as mock_render:
        render_gif(mol, gif_rot="y", output=tmp_path / "ensemble.gif")

    rendered_graph = mock_render.call_args.args[0].model.graph
    frame_one_types = {
        data["nci_type"]
        for *_edge, data in rendered_graph.edges(data=True)
        if data.get("molecule_index") == 1 and data.get("NCI")
    }
    assert "hbond" in frame_one_types


def test_ensemble_render_twice_no_mutation(tmp_path: Path) -> None:
    """render() must not mutate mol — second call must produce an identical graph."""
    xyz_path = _make_traj(tmp_path)
    mol = load(xyz_path, ensemble=True)
    n_nodes = mol.graph.number_of_nodes()
    node_attrs_before = {n: dict(mol.graph.nodes[n]) for n in mol.graph.nodes()}

    render(mol, output=tmp_path / "out1.svg")
    render(mol, output=tmp_path / "out2.svg")

    assert mol.graph.number_of_nodes() == n_nodes
    assert mol.ensemble is not None
    for n in mol.graph.nodes():
        assert mol.graph.nodes[n] == node_attrs_before[n]
    assert "<svg" in (tmp_path / "out1.svg").read_text()
    assert "<svg" in (tmp_path / "out2.svg").read_text()


def test_ensemble_exclude_filters_all_frames(tmp_path: Path) -> None:
    xyz_path = _make_triatomic_traj(tmp_path)
    mol = load(xyz_path, ensemble=True)

    filtered = _filter_molecule_atoms(mol, exclude="2")

    assert filtered.graph.number_of_nodes() == 2
    assert filtered.ensemble is not None
    assert filtered.ensemble.positions.shape == (3, 2, 3)
    assert [filtered.graph.nodes[n]["symbol"] for n in filtered.graph.nodes()] == ["C", "H"]
    result = render(filtered, output=tmp_path / "filtered.svg")
    assert isinstance(result, SVGResult)


def test_build_ensemble_with_filtered_reference_filters_trajectory_frames(tmp_path: Path) -> None:
    from dataclasses import replace

    import numpy as np

    xyz_path = _make_triatomic_traj(tmp_path)
    ref = _filter_molecule_atoms(load(xyz_path), exclude="2")
    source = ref._source()
    ref._source_frame = replace(source, nodes=tuple(reversed(source.nodes)))

    mol = load(xyz_path, ensemble=True, reference_mol=ref)

    assert mol.graph.number_of_nodes() == 2
    assert mol.ensemble is not None
    assert mol.ensemble.positions.shape == (3, 2, 3)
    np.testing.assert_allclose(mol.ensemble.positions[0], [[0, 0, 0], [0, 1, 0]], atol=1e-8)


def test_ensemble_unwrap_keeps_unchanged_manual_reference_owned(tmp_path: Path) -> None:
    from xyzrender import Molecule

    trajectory = tmp_path / "oxygen.xyz"
    trajectory.write_text(
        '2\nLattice="10 0 0 0 10 0 0 0 10" multiplicity=3\nO 0 0 0\nO 1.2 0 0\n'
        '2\nLattice="10 0 0 0 10 0 0 0 10" multiplicity=3\nO 9.7 0 0\nO .9 0 0\n'
    )
    source = load(trajectory)
    assert source.graph.edges[0, 1]["bond_order"] == 2.0
    reference = Molecule(graph=source.graph, cell_data=source.cell_data)
    mol = load(trajectory, ensemble=True, reference_mol=reference, auto_align=False)
    assert mol.graph.edges[0, 1]["bond_order"] == 2.0

    assert isinstance(render(mol, unwrap=True, orient=False), SVGResult)

    assert mol.graph.edges[0, 1]["bond_order"] == 2.0


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_ensemble_align_mismatched_atoms() -> None:
    """align() raises when a frame has a different atom count than the reference."""
    frames = [
        {"symbols": ["H", "O"], "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]},
        {"symbols": ["H"], "positions": [[0.1, 0.0, 0.0]]},
    ]
    with pytest.raises(ValueError, match="shape"):
        align(frames)


def test_render_ensemble_opacity_override(tmp_path: Path) -> None:
    """render(ensemble_mol, opacity=...) applies opacity to non-reference conformers."""
    xyz_path = _make_traj(tmp_path)
    mol = load(xyz_path, ensemble=True)
    default_svg = str(render(mol, orient=False, gradient=False, fog=False))
    faded_svg = str(render(mol, opacity=0.25, orient=False, gradient=False, fog=False))
    assert faded_svg != default_svg
    assert 'opacity="0.25"' in faded_svg


def test_ensemble_align_out_of_range_reference(tmp_path: Path) -> None:
    xyz_path = _make_traj(tmp_path)
    with pytest.raises(ValueError, match="reference_frame"):
        load(xyz_path, ensemble=True, reference_frame=99)
