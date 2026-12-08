from __future__ import annotations

from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import networkx as nx
import pytest

from xyzrender import Molecule, SVGResult, load, render
from xyzrender.types import RenderConfig

if TYPE_CHECKING:
    from pathlib import Path


def test_skeletal_style_renders_labels_without_atom_circles(tmp_path: Path) -> None:
    mol = load("examples/structures/ethanol.xyz")
    out = tmp_path / "ethanol_skeletal.svg"
    result = render(mol, config="skeletal", output=out)
    assert isinstance(result, SVGResult)
    root = ET.fromstring(out.read_text())
    assert not root.findall("{*}circle")
    assert {element.text for element in root.findall("{*}text")} >= {"O", "H"}


@pytest.mark.parametrize("atom_scale", [0.0, 1.0])
def test_skeletal_bond_has_one_emission_phase(atom_scale):
    graph = nx.Graph()
    graph.add_node(0, symbol="C", position=(-1.0, 0.0, 0.0))
    graph.add_node(1, symbol="C", position=(1.0, 0.0, 0.0))
    graph.add_edge(0, 1, bond_order=1.0)
    cfg = RenderConfig(auto_orient=False, skeletal_style=True, atom_scale=atom_scale)
    root = ET.fromstring(str(render(Molecule(graph), config=cfg)))
    assert len(root.findall("{*}line")) == 1
