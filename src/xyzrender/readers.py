"""High-level molecular structure readers.

Dispatches to :mod:`xyzrender.parsers` (format-specific parsers) and
:mod:`xyzrender.cube` (Gaussian cube files) based on file extension.
"""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import replace
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from xyzgraph import DATA, build_graph

from xyzrender.types import CellData, SourceInput

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    import networkx as nx

    from xyzrender.cube import CubeData

_Atoms: TypeAlias = list[tuple[str, tuple[float, float, float]]]

# Extensions recognised as QM *input* files (dispatched to inputs.py, not cclib).
_INPUT_EXTS = frozenset({".com", ".gjf", ".inp", ".nw", ".nwi", ".in", ".mop", ".coord", ".fdf", ".abi"})


def _is_vasp_file(path: str) -> bool:
    """Check if *path* is a VASP POSCAR/CONTCAR file."""
    p = Path(path)
    return p.suffix.lower() == ".vasp" or p.stem.upper() in {"POSCAR", "CONTCAR"}


def _read_qm_input(
    path: str,
    *,
    charge: int = 0,
    multiplicity=None,
    kekule: bool = False,
    rebuild: bool = False,
    quick: bool = False,
    bohr: bool | None = None,
) -> SourceInput:
    """Parse a QM input file and resolve its chemistry and periodic policies.

    Dispatch order (extension-first to avoid unnecessary file reads):

    1. **Unambiguous extensions** — skip straight to the right parser:
       ``.fdf`` → SIESTA, ``.abi`` → ABINIT, ``.com``/``.gjf``/``.nw``/… → generic sniffer
    2. **Ambiguous extensions** (``.in``, ``.inp``) — content-sniff to detect
       QE / SIESTA / ABINIT / CP2K, then fall back to generic sniffer.
    """
    from xyzrender.inputs import (
        parse_abinit_input,
        parse_cp2k_cell,
        parse_qe_input,
        parse_qm_input,
        parse_siesta_fdf,
    )
    from xyzrender.parsers import MolData

    p = path
    ext = Path(p).suffix.lower()
    # --- Detect periodic format from extension + first ~50 lines (single read) ---
    _ext_hints = {".fdf": "siesta", ".abi": "abinit"}
    detected = _ext_hints.get(ext)

    if detected is None:
        # Content-sniff: read first ~50 lines once, check leading tokens
        with open(p) as f:
            head = [f.readline() for _ in range(50)]
        # Collect first token and all tokens per line (comments stripped)
        first_tokens = set()
        all_tokens = set()
        for line in head:
            stripped = line.split("#")[0].split("!")[0].strip().lower()
            if stripped:
                parts = stripped.split()
                first_tokens.add(parts[0])
                all_tokens.update(parts)

        if first_tokens & {"&system", "&control", "atomic_positions", "cell_parameters"}:
            detected = "qe"
        elif all_tokens & {"chemicalspecieslabel", "atomiccoordinatesandatomicspecies"}:
            detected = "siesta"
        elif "znucl" in first_tokens and first_tokens & {"natom", "xred", "xcart", "xangst"}:
            detected = "abinit"
        elif first_tokens & {"&force_eval", "&cell", "&coord"}:
            detected = "cp2k"

    atoms = None
    lattice = None
    file_charge, file_mult = charge, multiplicity
    # --- Try detected periodic parser (fall through to generic sniffer on failure) ---
    if detected is not None:
        try:
            if detected == "qe":
                atoms, lattice, file_charge = parse_qe_input(p)
            elif detected == "siesta":
                atoms, lattice = parse_siesta_fdf(p)
            elif detected == "abinit":
                atoms, lattice = parse_abinit_input(p)
        except (ValueError, IndexError, KeyError):
            logger.debug("%s parser failed on %s, falling back to generic sniffer", detected, p)

    if atoms is None:
        # Gaussian, ORCA, NWChem, Q-Chem, Psi4, and periodic-parser fallback.
        atoms, file_charge, file_mult = parse_qm_input(p, bohr=bohr)
        # CP2K coordinates come from the generic parser; keep its quick policy.
        if detected == "cp2k":
            lattice = parse_cp2k_cell(p)
    else:
        quick = True
    c = charge if charge != 0 else file_charge
    m = multiplicity if multiplicity is not None else file_mult
    return SourceInput(
        MolData(atoms, bonds=None, charge=file_charge or 0, pbc_cell=lattice),
        charge=c,
        multiplicity=m,
        kekule=kekule,
        rebuild=rebuild,
        quick=quick,
        cell_data=CellData(lattice=lattice) if lattice is not None else None,
    )


# ---------------------------------------------------------------------------
# Public readers
# ---------------------------------------------------------------------------


def _read_cube_source(
    path: str | Path,
    charge: int = 0,
    multiplicity: int | None = None,
    kekule: bool = False,
    rebuild: bool = False,
    quick: bool = False,
) -> tuple[SourceInput, CubeData]:
    """Parse cube content, including explicit load_cube calls with any suffix."""
    from xyzrender.cube import parse_cube
    from xyzrender.parsers import MolData

    cube = parse_cube(path)
    return SourceInput(
        MolData(cube.atoms, bonds=None),
        charge=charge,
        multiplicity=multiplicity,
        kekule=kekule,
        rebuild=rebuild,
        quick=quick,
    ), cube


def read_source(
    path: str | Path,
    frame: int = 0,
    charge: int = 0,
    multiplicity: int | None = None,
    kekule: bool = False,
    rebuild: bool = False,
    quick: bool = False,
    bohr: bool | None = None,
) -> tuple[SourceInput, CubeData | None]:
    """Parse Angstrom source data and resolve intent before graph construction.

    Format-specific defaults belong here. The returned input retains file
    connectivity, colors, camera, and original cell geometry; graph construction
    consumes it without changing that parsed source.
    """
    import xyzrender.parsers as fmt

    p = str(path)
    logger.info("Loading %s", p)
    cell_data = None
    resolved_charge: int | None = charge

    if Path(p).suffix.lower() in {".cube", ".cub"}:
        return _read_cube_source(p, charge, multiplicity, kekule, rebuild, quick)
    elif p.endswith(".xyz"):
        # Ordinary XYZ loading deliberately selects the first source only.
        with open(p) as f:
            return next(
                _iter_xyz_sources(
                    f, charge=charge, multiplicity=multiplicity, kekule=kekule, rebuild=rebuild, quick=quick
                )
            ), None
    elif p.endswith((".mol", ".sdf", ".mol2", ".pdb", ".cjson")):
        data = fmt.parse(p, frame=frame)
        resolved_charge = charge if charge != 0 else data.charge
        if data.pbc_cell is not None:
            quick = quick or p.endswith((".pdb", ".cjson"))
            origin = np.zeros(3)
            if p.endswith(".pdb"):
                # PDB Cartesian coordinates need not be near the cell origin.
                centroid = np.array([pos for _, pos in data.atoms], dtype=float).mean(axis=0)
                origin = centroid - 0.5 * data.pbc_cell.sum(axis=0)
            cell_data = CellData(data.pbc_cell, origin)
    elif p.endswith(".smi"):
        smi = Path(p).read_text(encoding="utf-8").splitlines()[0].strip()
        data = fmt.parse_smiles(smi, kekule=kekule)
        resolved_charge = charge if charge != 0 else data.charge
    elif p.endswith((".cif", ".res", ".ins")):
        data = fmt.parse_cif(p) if p.endswith(".cif") else fmt.parse_shelxl(p)
        assert data.pbc_cell is not None
        cell_data = CellData(data.pbc_cell)
        quick = True
    elif _is_vasp_file(p):
        from xyzrender.inputs import parse_poscar

        atoms, lattice = parse_poscar(p)
        data = fmt.MolData(atoms, bonds=None, pbc_cell=lattice)
        cell_data = CellData(lattice)
        quick = True
    elif p.endswith(tuple(_INPUT_EXTS)):
        return _read_qm_input(
            p, charge=charge, multiplicity=multiplicity, kekule=kekule, rebuild=rebuild, quick=quick, bohr=bohr
        ), None
    else:
        # Unknown extension: try cclib, then the established input fallback.
        try:
            return _read_qm_sources(
                p, frame=-1, charge=charge, multiplicity=multiplicity, kekule=kekule, rebuild=rebuild, quick=quick
            )[0], None
        except (ValueError, AttributeError, ImportError):
            from xyzrender.inputs import parse_qm_input

            atoms, file_charge, file_mult = parse_qm_input(p)
        data = fmt.MolData(atoms, bonds=None, charge=file_charge or 0)
        resolved_charge = charge if charge != 0 else file_charge
        if multiplicity is None:
            multiplicity = file_mult

    return SourceInput(
        data,
        charge=resolved_charge,
        multiplicity=multiplicity,
        kekule=kekule,
        rebuild=rebuild,
        quick=quick,
        cell_data=cell_data,
    ), None


def load_molecule(
    path: str | Path,
    frame: int = 0,
    charge: int = 0,
    multiplicity: int | None = None,
    kekule: bool = False,
    rebuild: bool = False,
    quick: bool = False,
    bohr: bool | None = None,
) -> tuple[nx.Graph, CellData | None]:
    """Read a molecular structure file and build a graph.

    Dispatches on file extension.  Always returns ``(graph, crystal)`` where
    *crystal* is ``None`` for non-periodic structures.

    Parameters
    ----------
    path:
        Path to the input file.  Supported extensions: ``.xyz``, ``.cube``,
        ``.cub``,
        ``.mol``, ``.sdf``, ``.mol2``, ``.pdb``, ``.smi``, ``.cif``,
        ``.cjson``, and any format supported by cclib.
    frame:
        Zero-based frame index for multi-record SDF files and CJSON
        ``3dSets`` coordinate sets (default: 0).
    charge:
        Formal charge override (0 = use value from file when available).
    multiplicity:
        Spin multiplicity override (``None`` = use value from file).
    kekule:
        Convert aromatic bonds to alternating single/double (Kekulé form).
    rebuild:
        Force xyzgraph distance-based bond detection even when the file
        provides explicit connectivity.
    quick:
        Skip bond-order optimisation in xyzgraph (``build_graph(quick=True)``).
        Use when bond orders will be suppressed at render time — avoids
        computing them only to discard them.  Automatically ``True`` for
        CIF and PDB files with periodic boundary conditions.

    Returns
    -------
    graph : networkx.Graph
        Molecular graph with node ``symbol``/``position`` attributes and
        edge ``bond_order`` attributes.
    crystal : CellData or None
        Periodic lattice data for crystal structures, or ``None``.
    """
    source, _cube = read_source(path, frame, charge, multiplicity, kekule, rebuild, quick, bohr)
    graph = build_source(source)
    logger.info("Built graph: %d atoms, %d bonds", graph.number_of_nodes(), graph.number_of_edges())
    # extXYZ historically exposes its cell through graph metadata only.
    return graph, None if str(path).endswith(".xyz") else source.cell_data


def load_cube(
    path: str | Path,
    charge: int = 0,
    multiplicity: int | None = None,
    kekule: bool = False,
    quick: bool = False,
) -> tuple[nx.Graph, CubeData]:
    """Load molecular structure and orbital data from a Gaussian cube file.

    Returns both the molecular graph and the CubeData for orbital rendering.

    Parameters
    ----------
    path:
        Path to the ``.cube`` or ``.cub`` file.
    charge:
        Formal charge override.
    multiplicity:
        Spin multiplicity override.
    kekule:
        Convert aromatic bonds to Kekulé form.

    Returns
    -------
    graph : networkx.Graph
        Molecular graph built from the cube atom list.
    cube : CubeData
        Parsed cube file data (grid + atoms + metadata).
    """
    logger.info("Loading %s", path)
    source, cube = _read_cube_source(path, charge=charge, multiplicity=multiplicity, kekule=kekule, quick=quick)
    graph = build_source(source)
    logger.info(
        "Cube graph: %d atoms, %d bonds, MO %s", graph.number_of_nodes(), graph.number_of_edges(), cube.mo_index
    )
    return graph, cube


def graph_from_moldata(
    data: object,
    charge: int = 0,
    multiplicity: int | None = None,
    kekule: bool = False,
    rebuild: bool = False,
    quick: bool = False,
) -> nx.Graph:
    """Build a graph from MolData, using file bonds or xyzgraph detection.

    Parameters
    ----------
    data:
        :class:`~xyzrender.parsers.MolData` instance from any format parser.
    charge:
        Formal charge override (0 = use value from file).
    multiplicity:
        Spin multiplicity override.
    kekule:
        Convert aromatic bonds to Kekulé form.
    rebuild:
        If ``True``, ignore file connectivity and use xyzgraph detection.

    Returns
    -------
    networkx.Graph
        Molecular graph.
    """
    from xyzrender.parsers import MolData

    assert isinstance(data, MolData)
    return build_source(
        SourceInput(
            data,
            charge=charge if charge != 0 else data.charge,
            multiplicity=multiplicity,
            kekule=kekule,
            rebuild=rebuild,
            quick=quick,
        )
    )


def build_source(source: SourceInput) -> nx.Graph:
    """Bind chemistry once, preserving file bonds unless rebuilding is requested.

    The source already owns resolved charge, spin, and quick-mode defaults.
    Graph metadata receives its own cell and camera arrays so subsequent model
    preparation cannot move the retained parsed source.
    """
    import networkx as nx

    data = source.data
    if not source.rebuild and data.bonds is not None:
        graph: nx.Graph = nx.Graph()
        for i, (sym, pos) in enumerate(data.atoms):
            graph.add_node(i, symbol=sym, position=pos)
            if data.formal_charges is not None:
                graph.nodes[i]["formal_charge"] = data.formal_charges[i]
        for i, j, order in data.bonds:
            graph.add_edge(i, j, bond_order=order)
        # NCI site rules read per-atom formal_charge and valence; valence is the
        # non-metal bond-order sum, matching what xyzgraph's builder stamps.
        for i in graph.nodes:
            graph.nodes[i]["valence"] = sum(
                e["bond_order"] for j, e in graph[i].items() if graph.nodes[j]["symbol"] not in DATA.metals
            )
        isolated = sum(1 for n in graph.nodes if graph.degree(n) == 0)
        if isolated > 0:
            logger.warning(
                "%d/%d atoms have no bonds from file connectivity — use --rebuild to re-detect with xyzgraph",
                isolated,
                graph.number_of_nodes(),
            )
        else:
            logger.info(
                "Graph from file connectivity: %d atoms, %d bonds",
                graph.number_of_nodes(),
                graph.number_of_edges(),
            )
        graph.graph["total_charge"] = source.charge
        if source.multiplicity is not None:
            graph.graph["multiplicity"] = source.multiplicity
    else:
        graph = build_graph(
            data.atoms,
            charge=source.charge,
            multiplicity=source.multiplicity,
            kekule=source.kekule,
            quick=source.quick,
        )
        logger.info(
            "Graph rebuilt via xyzgraph: %d atoms, %d bonds",
            graph.number_of_nodes(),
            graph.number_of_edges(),
        )
    _stamp_file_colors(graph, data)
    if source.cell_data is not None:
        graph.graph["lattice"] = source.cell_data.lattice.copy()
        graph.graph["lattice_origin"] = source.cell_data.cell_origin.copy()
    if data.camera is not None:
        graph.graph["camera_rotation"] = data.camera.rotation.copy()
        if data.camera.perspective:
            logger.info("CJSON camera is perspective; xyzrender renders orthographically")
    return graph


def _stamp_file_colors(graph: nx.Graph, data) -> None:
    """Copy per-atom colours from *data* onto graph nodes as ``file_color``.

    These override CPK and preset element colours.  ``--cmap``,
    ``--mol-color``, and highlights still take precedence.
    """
    if not data.colors:
        return
    for i, hex_color in enumerate(data.colors):
        if i in graph.nodes:
            graph.nodes[i]["file_color"] = hex_color
    logger.debug("Applied %d per-atom colours from file", len(data.colors))


def load_ts_molecule(
    path: str | Path,
    charge: int = 0,
    multiplicity: int | None = None,
    mode: int = 0,
    ts_frame: int = 0,
    kekule: bool = False,
) -> tuple[nx.Graph, list[dict]]:
    """Load TS and detect forming/breaking bonds via graphRC.

    Accepts QM output files or multi-frame XYZ trajectories (e.g. IRC paths).
    Returns the TS graph (with ``TS=True`` edges) and the trajectory frames.

    Parameters
    ----------
    path:
        Path to the QM output file or multi-frame XYZ.
    charge:
        Formal charge.
    multiplicity:
        Spin multiplicity.
    mode:
        Vibrational mode index for TS detection.
    ts_frame:
        Frame index of the TS geometry in the trajectory.
    kekule:
        Convert aromatic bonds to Kekulé form.

    Returns
    -------
    graph : networkx.Graph
        TS graph with ``TS=True`` edges for forming/breaking bonds.
    frames : list of dict
        Trajectory frames as ``{"symbols": [...], "positions": [[x,y,z], ...]}``.
    """
    try:
        from graphrc import run_vib_analysis
    except ImportError:
        msg = "TS detection requires graphrc: pip install 'xyzrender[ts]'"
        raise ImportError(msg) from None

    logger.info("Running graphRC analysis on %s (ts_frame=%d)", path, ts_frame)
    results = run_vib_analysis(
        input_file=str(path),
        mode=mode,
        ts_frame=ts_frame,
        enable_graph=True,
        charge=charge,
        multiplicity=multiplicity,
        print_output=False,
    )

    graph = results["graph"]["ts_graph"]
    frames = results["trajectory"]["frames"]

    # Rebuild graph with Kekule bond orders if requested, copying TS attributes
    if kekule:
        ts_frame_data = frames[ts_frame]
        atoms = list(zip(ts_frame_data["symbols"], [tuple(p) for p in ts_frame_data["positions"]], strict=True))
        kekule_graph = build_graph(atoms, charge=charge, multiplicity=multiplicity, kekule=True)
        for i, j, d in graph.edges(data=True):
            if d.get("TS", False):
                if kekule_graph.has_edge(i, j):
                    kekule_graph[i][j].update({k: v for k, v in d.items() if k.startswith(("TS", "vib"))})
                else:
                    kekule_graph.add_edge(i, j, **{k: v for k, v in d.items() if k.startswith(("TS", "vib"))})
        graph = kekule_graph

    logger.info(
        "TS graph: %d atoms, %d bonds, %d frames", graph.number_of_nodes(), graph.number_of_edges(), len(frames)
    )
    return graph, frames


# ---------------------------------------------------------------------------
# Graph enrichment
# ---------------------------------------------------------------------------


def detect_nci(graph: nx.Graph, nci_types: bool | str | list[str] = True) -> nx.Graph:
    """Detect non-covalent interactions and return a decorated graph.

    Uses xyzgraph's NCI detection algorithm.  Returns a new graph with
    ``NCI=True`` edges for each detected interaction.  Pi-system interactions
    use centroid dummy nodes (``symbol="*"``).

    Parameters
    ----------
    graph:
        Molecular graph built by xyzgraph (e.g. from :func:`load_molecule`).
    nci_types:
        ``True`` selects every detected interaction.  Exact xyzgraph type
        names and the ``hb``, ``pi``, and ``ion`` groups may be supplied as
        a string or list.

    Returns
    -------
    networkx.Graph
        New graph with NCI edges and centroid nodes added.
    """
    from xyzgraph.nci import build_nci_graph

    logger.info("Detecting NCI interactions")
    from xyzrender.nci_filter import filter_ncis

    if "ncis" in graph.graph:
        graph.remove_edges_from([(i, j) for i, j, data in graph.edges(data=True) if data.get("NCI")])
        graph.remove_nodes_from(graph.graph.get("nci_centroid", []))
        for key in ("ncis", "nci_centroid", "nci_centroid_sites"):
            graph.graph.pop(key, None)

    from xyzgraph import detect_ncis

    ncis = filter_ncis(detect_ncis(graph), nci_types)
    graph.graph["ncis"] = ncis
    nci_graph = build_nci_graph(graph, ncis)
    logger.info("Detected %d NCI interactions", len(ncis))
    return nci_graph


# ---------------------------------------------------------------------------
# Trajectory loading
# ---------------------------------------------------------------------------


def _iter_xyz_sources(
    lines: Iterable[str],
    *,
    charge: int = 0,
    multiplicity: int | None = None,
    kekule: bool = False,
    rebuild: bool = False,
    quick: bool = False,
) -> Iterator[SourceInput]:
    """Read XYZ atoms and their own comment in one pass, without chemistry.

    Admission and atom-line errors match xyzgraph's public XYZ readers.
    Keeping this iterator lazy preserves first-frame loading when later
    frames are malformed; blank header lines and varying counts are valid.
    """
    from xyzrender.parsers import MolData

    stream = iter(lines)
    frame_index = 0
    line_number = 0
    for header in stream:
        line_number += 1
        if not header.strip():
            continue
        try:
            count = int(header.strip())
        except ValueError:
            raise ValueError(f"Frame {frame_index}: expected atom count at line {line_number}") from None
        if count < 0:
            raise ValueError(f"Frame {frame_index}: atom count must be non-negative")
        comment = next(stream, None)
        if comment is None:
            raise ValueError(f"Frame {frame_index}: missing comment line")
        line_number += 1
        atom_lines = list(islice(stream, count))
        if len(atom_lines) < count:
            raise ValueError(f"Frame {frame_index} truncated: expected {count} atoms, found {len(atom_lines)}")
        line_number += count
        atoms: _Atoms = []
        for atom_index, line in enumerate(atom_lines):
            parts = line.split()
            if len(parts) < 4:
                raise ValueError(f"Frame {frame_index}, atom {atom_index}: expected at least 4 columns")
            atom = _parse_atom_fields(parts)
            if atom is None:
                raise ValueError(f"Frame {frame_index}, atom {atom_index}: invalid coordinates")
            element = parts[0]
            if element.isdigit():
                if int(element) not in DATA.n2s:
                    raise ValueError(f"Frame {frame_index}, atom {atom_index}: unknown atomic number {int(element)}")
            elif element not in DATA.s2n:
                raise ValueError(f"Frame {frame_index}, atom {atom_index}: unknown element symbol '{element}'")
            atoms.append(atom)

        file_charge, file_mult = _parse_extxyz_charge_mult(comment)
        lattice = _parse_extxyz_lattice(comment)
        cell_data = None
        if lattice is not None:
            origin = _parse_extxyz_origin(comment)
            cell_data = CellData(lattice, np.zeros(3) if origin is None else origin)
        yield SourceInput(
            MolData(atoms, bonds=None, charge=file_charge or 0, pbc_cell=lattice),
            charge=charge if charge != 0 else (file_charge or 0),
            multiplicity=multiplicity if multiplicity is not None else file_mult,
            kekule=kekule,
            rebuild=rebuild,
            quick=quick,
            cell_data=cell_data,
        )
        frame_index += 1
    if frame_index == 0:
        raise ValueError("Empty XYZ file")


def _read_frame_sources(
    path_or_rdkit,
    *,
    var_atoms: bool = False,
    charge: int = 0,
    multiplicity: int | None = None,
    kekule: bool = False,
    rebuild: bool = False,
    quick: bool = False,
) -> list[SourceInput]:
    """Load complete ordered frame inputs; selection never reloads a source."""
    if _looks_like_rdkit_mol(path_or_rdkit):
        from xyzrender.parsers import parse_molobject

        get_conformers = getattr(path_or_rdkit, "GetConformers", None)
        if not callable(get_conformers):
            raise AttributeError("Molecule doesn't have conformers attribute")
        conformers = list(get_conformers())
        sources = []
        if conformers:
            data = parse_molobject(path_or_rdkit, conf_id=conformers[0].GetId(), kekule=kekule)
            for index, conformer in enumerate(conformers):
                frame_data = data
                if index:
                    atoms = [
                        (symbol, (float(x), float(y), float(z)))
                        for (symbol, _), (x, y, z) in zip(data.atoms, conformer.GetPositions(), strict=True)
                    ]
                    frame_data = replace(data, atoms=atoms)
                sources.append(
                    SourceInput(
                        frame_data,
                        charge=charge if charge != 0 else data.charge,
                        multiplicity=multiplicity,
                        kekule=kekule,
                        rebuild=rebuild,
                        quick=quick,
                    )
                )
    else:
        p = str(path_or_rdkit)
        logger.info("Loading trajectory from %s", p)
        if p.endswith(".xyz"):
            with open(p) as f:
                sources = list(
                    _iter_xyz_sources(
                        f, charge=charge, multiplicity=multiplicity, kekule=kekule, rebuild=rebuild, quick=quick
                    )
                )
        else:
            sources = _read_qm_sources(
                p, charge=charge, multiplicity=multiplicity, kekule=kekule, rebuild=rebuild, quick=quick
            )
    logger.info("Loaded %d frames", len(sources))

    counts = [len(source.data.atoms) for source in sources]
    if counts and len(set(counts)) > 1:
        if not var_atoms:
            first_n = counts[0]
            bad_idx, bad_n = next((i, n) for i, n in enumerate(counts) if n != first_n)
            raise ValueError(
                f"Trajectory has non-uniform atom counts: first frame has {first_n} atoms, "
                f"frame {bad_idx} has {bad_n}. If this is intentional, use --var-atoms"
            )
        logger.info(
            "Trajectory has non-uniform atom counts (min=%d, max=%d atoms); var_atoms=True",
            min(counts),
            max(counts),
        )
    return sources


def load_trajectory_frames(path: str | Path, *, var_atoms: bool = False) -> list[dict]:
    """Load all frames from a multi-frame XYZ or QM output (cclib).

    Returns list of ``{"symbols": [...], "positions": [[x,y,z], ...]}``
    matching the graphRC frame format.

    Parameters
    ----------
    path:
        Path to a multi-frame XYZ file or QM output file.
    var_atoms:
        Allow frames with differing atom counts instead of raising
        ``ValueError`` (default: treat a non-uniform trajectory as malformed).

    Returns
    -------
    list of dict
        One entry per frame.
    """
    return [
        {
            "symbols": [symbol for symbol, _ in source.data.atoms],
            "positions": [list(position) for _, position in source.data.atoms],
        }
        for source in _read_frame_sources(path, var_atoms=var_atoms)
    ]


def load_stdin(charge: int = 0, multiplicity: int | None = None, kekule: bool = False) -> nx.Graph:
    """Read atoms from stdin — auto-detects XYZ and line-by-line formats.

    Parameters
    ----------
    charge:
        Formal charge.
    multiplicity:
        Spin multiplicity.
    kekule:
        Convert aromatic bonds to Kekulé form.

    Returns
    -------
    networkx.Graph
        Molecular graph.
    """
    text = sys.stdin.read()
    atoms = _parse_auto(text)
    # Try to extract charge/mult from piped text (user flags take priority)
    from xyzrender.inputs import _get_charge_mult

    lines = text.splitlines()
    fc, fm = _get_charge_mult(lines, 0)
    c = charge if charge != 0 else fc
    m = multiplicity if multiplicity is not None else fm
    return build_graph(atoms, charge=c, multiplicity=m, kekule=kekule)


def _parse_auto(text: str) -> list[tuple[str, tuple[float, float, float]]]:
    """Auto-detect format: standard XYZ or line-by-line (symbol/Z x y z)."""
    lines = text.splitlines()
    header = next((line for line in lines if line.strip()), None)
    if header is None:
        return []
    try:
        int(header.strip())
    except ValueError:
        return _parse_lines(lines)
    return next(_iter_xyz_sources(lines)).data.atoms


def _parse_atom_fields(parts: list[str]) -> tuple[str, tuple[float, float, float]] | None:
    """Read the shared symbol/atomic-number and three coordinate fields."""
    if len(parts) < 4:
        return None
    try:
        position = (float(parts[1]), float(parts[2]), float(parts[3]))
    except ValueError:
        return None
    symbol = parts[0]
    if symbol not in DATA.s2n:
        try:
            symbol = DATA.n2s[int(symbol)]
        except (ValueError, KeyError):
            pass
    return symbol, position


def _parse_lines(lines: list[str]) -> list[tuple[str, tuple[float, float, float]]]:
    """Parse line-by-line atom format: 'symbol x y z' or 'Z x y z'."""
    return [atom for line in lines if (atom := _parse_atom_fields(line.split())) is not None]


def _read_qm_sources(
    path: str,
    *,
    frame: int | None = None,
    charge: int = 0,
    multiplicity: int | None = None,
    kekule: bool = False,
    rebuild: bool = False,
    quick: bool = False,
) -> list[SourceInput]:
    """Parse cclib once, selecting coordinates before constructing frame input.

    cclib supplies Angstrom coordinates and global charge/spin; it does not
    expose a periodic cell. ``frame=None`` retains every geometry, while
    ordinary loading requests only the last one with ``frame=-1``.
    """
    try:
        import cclib
    except ImportError:
        msg = "QM output parsing requires cclib"
        raise ImportError(msg) from None

    logging.getLogger("cclib").setLevel(logging.CRITICAL)
    parser = cclib.io.ccopen(path, loglevel=logging.CRITICAL)
    if parser is None:
        msg = f"cclib could not identify the file type of {path}"
        raise ValueError(msg)
    try:
        data = parser.parse()
    except Exception as e:
        logger.debug("cclib raised during parse; attempting to use partial data: %s", e)
        data = parser

    coords = getattr(data, "atomcoords", None)
    if frame is not None and (not hasattr(data, "atomnos") or coords is None or len(coords) == 0):
        msg = f"No coordinates found in {path}"
        raise ValueError(msg)
    coords = [] if coords is None else coords
    if frame is None:
        logger.info(
            "cclib %s parsed %d frame(s) from %s (parser=%s)",
            getattr(cclib, "__version__", "unknown"),
            len(coords),
            path,
            type(parser).__name__,
        )
        if len(coords) <= 1:
            logger.warning(
                "only %d frame(s) parsed from %s — file may not contain the expected "
                "multistep data. Check cclib version or file format.",
                len(coords),
                path,
            )
    else:
        coords = [coords[frame]]

    from xyzrender.parsers import MolData

    symbols = [DATA.n2s[int(number)] for number in data.atomnos]
    file_charge = getattr(data, "charge", 0)
    file_mult = getattr(data, "mult", None)
    return [
        SourceInput(
            MolData(
                [(symbol, (float(x), float(y), float(z))) for symbol, (x, y, z) in zip(symbols, step, strict=True)],
                bonds=None,
                charge=file_charge or 0,
            ),
            charge=charge if charge != 0 else file_charge,
            multiplicity=multiplicity if multiplicity is not None else file_mult,
            kekule=kekule,
            rebuild=rebuild,
            quick=quick,
        )
        for step in coords
    ]


def _looks_like_rdkit_mol(obj) -> bool:
    """Return True if *obj* looks like an RDKit Mol without importing rdkit."""
    cls = type(obj)
    return (
        cls.__name__ == "Mol"
        and cls.__module__.startswith("rdkit.")
        and hasattr(obj, "GetAtoms")
        and hasattr(obj, "GetNumAtoms")
    )


def _parse_extxyz_lattice(comment: str) -> np.ndarray | None:
    """Extract Lattice matrix from an XYZ comment line.

    Handles two formats:

    - extXYZ: ``Lattice="a11 a12 a13 a21 a22 a23 a31 a32 a33"``
    - Bare 9-float: comment line is exactly 9 space-separated floats

    Parameters
    ----------
    comment:
        The comment (second) line of an XYZ file.

    Returns
    -------
    numpy.ndarray or None
        Shape ``(3, 3)`` float array (row vectors a, b, c) or ``None``.
    """
    m = re.search(r'Lattice\s*=\s*"([^"]+)"', comment, re.IGNORECASE)
    if m:
        vals_str = m.group(1)
        try:
            vals = [float(x) for x in vals_str.split()]
        except ValueError:
            logger.warning("extXYZ Lattice= found but content is not numeric: %r", vals_str)
            return None
        if len(vals) != 9:
            logger.warning("extXYZ Lattice= found but expected 9 values, got %d: %r", len(vals), vals_str)
            return None
        return np.array(vals, dtype=float).reshape(3, 3)

    # Bare 9-float fallback (no Lattice= key — comment is exactly 9 floats)
    stripped = comment.strip()
    try:
        vals = [float(x) for x in stripped.split()]
    except ValueError:
        return None
    if len(vals) != 9:
        return None
    return np.array(vals, dtype=float).reshape(3, 3)


def _parse_extxyz_origin(comment: str) -> np.ndarray | None:
    """Extract cell Origin from an extXYZ comment line.

    Looks for ``Origin="ox oy oz"`` and returns a ``(3,)`` float array or
    ``None`` if the key is absent.

    Parameters
    ----------
    comment:
        The comment (second) line of an XYZ file.

    Returns
    -------
    numpy.ndarray or None
        Shape ``(3,)`` float array or ``None``.
    """
    m = re.search(r'Origin\s*=\s*"([^"]+)"', comment, re.IGNORECASE)
    if not m:
        return None
    try:
        vals = [float(x) for x in m.group(1).split()]
    except ValueError:
        return None
    if len(vals) != 3:
        return None
    return np.array(vals, dtype=float)


def _parse_extxyz_charge_mult(comment: str) -> tuple[int | None, int | None]:
    """Extract charge and multiplicity from an extXYZ comment line.

    Recognises common key aliases (case-insensitive):
    ``charge``, ``c``, ``crg`` for charge;
    ``mult``, ``multiplicity``, ``m`` for multiplicity.
    """
    charge: int | None = None
    mult: int | None = None
    for key in ("charge", "crg", "c"):
        m = re.search(rf'\b{key}\s*=\s*"?(-?\d+)"?', comment, re.IGNORECASE)
        if m:
            charge = int(m.group(1))
            break
    for key in ("multiplicity", "mult", "m"):
        m = re.search(rf'\b{key}\s*=\s*"?(\d+)"?', comment, re.IGNORECASE)
        if m:
            mult = int(m.group(1))
            break
    return charge, mult
