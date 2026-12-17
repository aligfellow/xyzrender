"""Shared pytest fixtures and lightweight synthetic builders for xyzrender tests."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np
import pytest

from xyzrender import load
from xyzrender.align import apply_view, hkl_view_pose
from xyzrender.cube import CubeData
from xyzrender.types import Molecule

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

STRUCTURES = Path(__file__).parent.parent / "examples" / "structures"


def make_graph(
    atoms: Sequence[tuple[Any, ...]],
    edges: Iterable[tuple[Any, ...]] = (),
    **graph_attrs: Any,
) -> nx.Graph:
    """Build a minimal ``nx.Graph`` from ``(symbol, pos[, node_attrs])`` tuples and optional edges."""
    g = nx.Graph(**graph_attrs)
    for i, item in enumerate(atoms):
        sym, pos = item[0], item[1]
        extra = item[2] if len(item) > 2 else {}
        g.add_node(i, symbol=str(sym), position=tuple(float(v) for v in pos), **extra)
    for edge in edges:
        u, v = int(edge[0]), int(edge[1])
        if len(edge) == 2:
            g.add_edge(u, v, bond_order=1.0)
        elif isinstance(edge[2], dict):
            g.add_edge(u, v, **edge[2])
        else:
            g.add_edge(u, v, bond_order=float(edge[2]))
    return g


def make_cube(
    data: np.ndarray,
    *,
    shape: tuple[int, int, int] | None = None,
    origin: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    steps: np.ndarray | None = None,
    step: float = 0.5,
    atoms: Sequence[tuple[str, tuple[float, float, float]]] = (("H", (0.0, 0.0, 0.0)),),
    mo_index: int | None = None,
    dtype: Any = np.float32,
) -> CubeData:
    """Construct a minimal ``CubeData`` for synthetic volumetric surface tests."""
    arr = np.asarray(data, dtype=dtype)
    if shape is not None:
        arr = arr.reshape(shape)
    step_arr = np.eye(3, dtype=float) * step if steps is None else np.array(steps, dtype=float)
    return CubeData(
        atoms=list(atoms),
        origin=np.array(origin, dtype=float),
        steps=step_arr,
        grid_shape=(int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])),
        grid_data=arr,
        mo_index=mo_index,
    )


def apply_hkl(graph: nx.Graph, cell_data: Any, axis_str: str, cfg: Any) -> None:
    """Orient *graph* and *cell_data* onto crystallographic view *axis_str*."""
    apply_view(Molecule(graph=graph, cell_data=cell_data), cfg, hkl_view_pose(graph, cell_data, axis_str))


@pytest.fixture
def inline_gif(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force ``gif._parallel_render`` onto its inline path (no ProcessPoolExecutor spawn)."""
    monkeypatch.setattr("multiprocessing.get_start_method", lambda: "spawn")
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__file__="/nonexistent"))


@pytest.fixture(scope="session")
def _caffeine_base():
    return load(STRUCTURES / "caffeine.xyz")


@pytest.fixture(scope="session")
def _ethanol_base():
    return load(STRUCTURES / "ethanol.xyz")


@pytest.fixture(scope="session")
def _caffeine_cell_base():
    return load(STRUCTURES / "caffeine_cell.xyz", cell=True)


@pytest.fixture(scope="module")
def caffeine(_caffeine_base):
    return _caffeine_base.copy()


@pytest.fixture(scope="module")
def ethanol(_ethanol_base):
    return _ethanol_base.copy()


@pytest.fixture(scope="module")
def caffeine_cell(_caffeine_cell_base):
    return _caffeine_cell_base.copy()
