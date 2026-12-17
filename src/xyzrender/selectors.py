"""Element-category resolver for atom selection.

Provides a mini-language for selecting atoms by element symbol or
category (``M``, ``sbm``, ``L``, ``het``).  Used by :mod:`bond_rules`
and available for future reuse in style regions, highlights, etc.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from xyzgraph import DATA

if TYPE_CHECKING:
    import networkx as nx

BondPairsSpec = str | tuple[int, int] | Sequence[str | tuple[int, int]]

_ORIGINAL_INDEX_ATTR = "_xyzrender_original_index"


def original_index_map(graph: nx.Graph, *, real_atoms: bool = False) -> dict[int, int] | None:
    """Map original zero-based scalar labels to actual graph node IDs.

    Return None when no original labels are present. Scalar duplicate labels
    keep the last node; set-valued selectors retain every match. ``real_atoms``
    only excludes dummy nodes from this lookup.
    """
    if not any(_ORIGINAL_INDEX_ATTR in data for _, data in graph.nodes(data=True)):
        return None
    return {
        int(data.get(_ORIGINAL_INDEX_ATTR, node)): node
        for node, data in graph.nodes(data=True)
        if not real_atoms or data.get("symbol", "") != "*"
    }


# ---------------------------------------------------------------------------
# Category definitions
# ---------------------------------------------------------------------------

# Element symbols recognised by xyzgraph (1- or 2-char, title-case).
_ALL_SYMBOLS: frozenset[str] = frozenset(DATA.s2n.keys())

_STATIC_CATEGORIES: dict[str, frozenset[str]] = {
    "M": frozenset(DATA.metals),
    "sbm": frozenset(DATA.sblock_metals),
    "L": frozenset(s for s in DATA.s2n if s not in DATA.metals),
    "het": frozenset(s for s in DATA.s2n if s not in DATA.metals and s not in ("C", "H")),
    # Main-group buckets keyed by IUPAC group.  Overlaps with M (e.g. Al ∈ triel
    # ∩ M) and with each other (As ∈ pnic; metalloid status is implicit) are
    # intentional — set unions in the caller resolve membership.
    "hal": frozenset({"F", "Cl", "Br", "I", "At"}),
    "pnic": frozenset({"N", "P", "As", "Sb", "Bi"}),
    "chal": frozenset({"O", "S", "Se", "Te", "Po"}),
    "noble": frozenset({"He", "Ne", "Ar", "Kr", "Xe", "Rn"}),
    "triel": frozenset({"B", "Al", "Ga", "In", "Tl"}),
    "tetrel": frozenset({"C", "Si", "Ge", "Sn", "Pb"}),
}

# Topological categories — handled by callers, no associated element set.
_TOPOLOGICAL_CATEGORIES: frozenset[str] = frozenset({"pi"})

_VALID_TOKENS_HELP = "Valid categories: " + ", ".join(list(_STATIC_CATEGORIES) + sorted(_TOPOLOGICAL_CATEGORIES))


def normalize_token(token: str) -> str:
    """Normalise a category/element token and validate it.

    Categories are matched case-insensitively against the keys of
    :data:`_STATIC_CATEGORIES` plus the topological ``pi`` rule.  Element
    symbols are title-cased (``fe`` → ``Fe``).

    Raises :class:`ValueError` if *token* is not a recognised category
    or element symbol.
    """
    low = token.lower()
    for cat_key in _STATIC_CATEGORIES:
        if low == cat_key.lower():
            return cat_key
    if low in _TOPOLOGICAL_CATEGORIES:
        return low
    title = token.capitalize()
    if title in _ALL_SYMBOLS:
        return title
    raise ValueError(
        f"Unknown category or element symbol {token!r}. {_VALID_TOKENS_HELP}. Or use an element symbol (Fe, Li, O, …)."
    )


def resolve_element_set(token: str) -> frozenset[str]:
    """Resolve a category or element token to a set of element symbols.

    Parameters
    ----------
    token:
        One of:

        * ``"M"`` - all metals (``DATA.metals``)
        * ``"sbm"`` - s-block metals (``DATA.sblock_metals``)
        * ``"L"`` - non-metals (complement of metals present in *all known symbols*)
        * ``"het"`` - heteroatoms (not C, not H, not metal)
        * ``"hal"`` - halogens (group 17: F, Cl, Br, I, At)
        * ``"pnic"`` - pnictogens (group 15: N, P, As, Sb, Bi)
        * ``"chal"`` - chalcogens (group 16: O, S, Se, Te, Po)
        * ``"noble"`` - noble gases (group 18: He, Ne, Ar, Kr, Xe, Rn)
        * ``"triel"`` - triels / group 13: B, Al, Ga, In, Tl
        * ``"tetrel"`` - tetrels / group 14: C, Si, Ge, Sn, Pb
        * An element symbol (``"Fe"``, ``"Li"``, …)

    Returns
    -------
    frozenset[str]
        Set of matching element symbols.

    Raises
    ------
    ValueError
        If *token* is not a recognised category or element symbol.
    """
    norm = normalize_token(token)
    if norm in _STATIC_CATEGORIES:
        return _STATIC_CATEGORIES[norm]
    if norm in _ALL_SYMBOLS:
        return frozenset({norm})
    # Topological categories (e.g. "pi") pass normalize_token but have no
    # element set — they're handled separately in bond_rules.py.
    raise ValueError(
        f"{token!r} cannot be resolved to an element set. "
        f"{_VALID_TOKENS_HELP}. Or use an element symbol (Fe, Li, O, …)."
    )


def nodes_by_original_index(graph: nx.Graph) -> dict[int, list[int]]:
    """Map 0-based original input atom IDs to all matching real non-ghost graph node IDs.

    Handles both filtered graphs (``_ORIGINAL_INDEX_ATTR``) and replicated
    supercells (``STYLE_SOURCE``), excluding dummy ``*`` and ghost ``image`` nodes.
    """
    from xyzrender.types import STYLE_SOURCE

    by_orig: dict[int, list[int]] = {}
    for nid, data in graph.nodes(data=True):
        if data.get("symbol") == "*" or data.get("image"):
            continue
        src = data.get(STYLE_SOURCE, nid)
        orig = data.get(
            _ORIGINAL_INDEX_ATTR,
            graph.nodes[src].get(_ORIGINAL_INDEX_ATTR, src) if src in graph else src,
        )
        by_orig.setdefault(orig, []).append(nid)
    return by_orig


def matches_ligand_filter(chain: str, resname: str, spec: str) -> bool:
    """Return True if *(chain, resname)* matches a ligand selector like ``'6IC'`` or ``'A:6IC'``."""
    s = spec.strip()
    if ":" in s:
        ch_req, rn_req = s.split(":", 1)
        return chain.upper() == ch_req.strip().upper() and resname.upper() == rn_req.strip().upper()
    return resname.upper() == s.upper()


def resolve_atom_indices(spec: str, graph: nx.Graph) -> set[int]:
    """Resolve a spec string to a set of 0-indexed atom indices in *graph*.

    Accepts comma-separated tokens where each token is a category/element
    (``"M"``, ``"Fe"``), a numeric index (``"8"``), a numeric range
    (``"1-5"``), or on protein graphs a role alias (``"ligand"``,
    ``"sidechains"``, ``"pocket"``) or ligand/ion resname (``"6IC"``,
    ``"GDP"``, ``"A:6IC"``).  Numeric specs are 1-indexed (converted to
    0-indexed).

    The ``L`` and ``het`` category tokens are **graph-context-aware**: when the
    graph has metals they resolve to *atoms bonded to a metal* (the chemistry
    meaning of "ligand" / "ligand-heteroatom"), not the literal element
    complement.  Without metals in the graph they fall back to the full
    element set.  Specific element tokens (``Fe``, ``P``, ``Cl``, …) and
    group tokens (``hal``, ``pnic``, ``chal``, ``noble``, ``triel``,
    ``tetrel``) are always literal element-set matches.

    Examples: ``"1,2-4,M,N"`` → union of {0}, {1,2,3}, metals, nitrogens.
    ``"hal"`` → every halogen atom; ``"chal,pnic"`` → all O/S/Se/Te/Po and
    N/P/As/Sb/Bi atoms.

    Parameters
    ----------
    spec:
        Comma-separated categories, element symbols, protein roles/resnames,
        or 1-indexed numeric ranges.
    graph:
        The molecular graph to resolve against.

    Returns
    -------
    set[int]
        0-indexed atom indices.
    """
    # Comma-separated multi-spec: split, resolve each, union.
    if "," in spec:
        result: set[int] = set()
        for part in spec.split(","):
            stripped = part.strip()
            if stripped:
                result |= resolve_atom_indices(stripped, graph)
        return result
    # "all" / "*": every atom in the graph (symbol != "*" excludes NCI centroid
    # dummy nodes, which aren't real atoms).
    stripped_low = spec.strip().lower()
    if stripped_low in {"all", "*"}:
        return {nid for nid, data in graph.nodes(data=True) if data.get("symbol", "") != "*"}
    # Protein role aliases (only on protein graphs or empty apo graphs, so mistaken
    # "ligand" on non-protein organometallics still raises ValueError instead of no-oping).
    has_protein_roles = len(graph) == 0 or any("protein_role" in d for _, d in graph.nodes(data=True))
    if has_protein_roles:
        if stripped_low in {"ligand", "ligands"}:
            return {nid for nid, data in graph.nodes(data=True) if data.get("protein_role") == "ligand"}
        if stripped_low in {"sidechain", "sidechains", "pocket"}:
            return {nid for nid, data in graph.nodes(data=True) if data.get("protein_role") == "sidechain"}
    # Numeric range?  Check BEFORE normalize_token (which rejects digits).
    # Filtered render graphs may carry the original 0-indexed atom number so
    # user-facing selectors can still refer to the input file after relabeling.
    if re.fullmatch(r"\d+(-\d+)?", spec.strip()):
        from xyzrender.types import STYLE_SOURCE

        stripped = spec.strip()
        if "-" in stripped:
            a, b = stripped.split("-")
            wanted = set(range(int(a) - 1, int(b)))
        else:
            wanted = {int(stripped) - 1}
        has_map = any(_ORIGINAL_INDEX_ATTR in data or STYLE_SOURCE in data for _, data in graph.nodes(data=True))
        if has_map:
            by_orig = nodes_by_original_index(graph)
            out: set[int] = set()
            for orig in wanted:
                out.update(by_orig.get(orig, ()))
            return out
        # Unfiltered graph: exclude dummy '*' and ghost 'image' nodes while preserving
        # out-of-range IDs so callers like only/exclude and surf/void validate loudly.
        return {
            nid
            for nid in wanted
            if nid not in graph or (graph.nodes[nid].get("symbol") != "*" and not graph.nodes[nid].get("image"))
        }

    def _match_protein_ligand() -> set[int]:
        tok = spec.strip()
        return {
            nid
            for nid, data in graph.nodes(data=True)
            if data.get("protein_role") in ("ligand", "ion")
            and matches_ligand_filter(str(data.get("chain", "")), str(data.get("resname", "")), tok)
        }

    # Category / element (fall back to protein ligand/ion resname e.g. "6IC", "GDP", "PI", "NO", "A:6IC")
    try:
        norm = normalize_token(spec.strip())
        symbols = resolve_element_set(norm)
    except ValueError:
        lig_matches = _match_protein_ligand()
        if lig_matches:
            return lig_matches
        raise
    matched = {nid for nid, data in graph.nodes(data=True) if data.get("symbol") in symbols}
    # Chemistry-aware narrowing: L and het mean "ligand" and "ligand-heteroatom"
    # respectively — atoms bonded to a metal.  When the graph has no metals
    # this is a no-op (full element-set fallback).
    if norm in {"L", "het"}:
        metals = {nid for nid, data in graph.nodes(data=True) if data.get("symbol") in DATA.metals}
        if metals:
            matched = {n for n in matched if any(nb in metals for nb in graph.neighbors(n))}
    if not matched:
        lig_matches = _match_protein_ligand()
        if lig_matches:
            return lig_matches
    return matched


def _as_int_pair(val: object) -> tuple[int, int] | None:
    if isinstance(val, (tuple, list)) and len(val) == 2:
        a, b = val
        if isinstance(a, int) and not isinstance(a, bool) and isinstance(b, int) and not isinstance(b, bool):
            return (a, b)
    return None


def _parse_pair_str(text: str, *, offset: int) -> list[tuple[int, int]]:
    if not text.strip():
        return []
    pairs: list[tuple[int, int]] = []
    for raw_part in re.split(r",|(?<!-)\s+(?!-)", text.strip()):
        segment = raw_part.strip()
        if not segment:
            continue
        tokens = segment.split("-")
        if len(tokens) != 2:
            raise ValueError(f"Invalid pair {segment!r}: expected exactly one '-' per segment (e.g. 1-6,3-4)")
        try:
            a, b = int(tokens[0].strip()), int(tokens[1].strip())
        except ValueError as e:
            raise ValueError(f"Invalid pair {segment!r}: atom indices must be integers (e.g. 1-6,3-4)") from e
        pairs.append((a - offset, b - offset))
    return pairs


def parse_bond_pairs(spec: BondPairsSpec, *, one_indexed: bool = True) -> list[tuple[int, int]]:
    """Parse manual bond-pair specifications into ``(i, j)`` integer tuples.

    Accepts a string (``"1-2"``, ``"1-2,3-4"``, ``"1-2 3-4"``), a single 2-int
    pair (``(1, 2)`` or ``[1, 2]``), or a sequence of strings and/or 2-int pairs
    (``["1-2", "3-4"]``, ``[(1, 2), (3, 4)]``).  Empty strings and empty lists
    return ``[]``.  Set ``one_indexed=False`` to shift parsed indices down by 1.
    """
    offset = 0 if one_indexed else 1
    if isinstance(spec, str):
        return _parse_pair_str(spec, offset=offset)
    single = _as_int_pair(spec)
    if single is not None:
        return [(single[0] - offset, single[1] - offset)]
    if not isinstance(spec, Sequence):
        raise ValueError(f"Invalid bond pairs {spec!r}: expected a string like '1-2' or sequence of pairs")
    pairs: list[tuple[int, int]] = []
    for item in spec:
        if isinstance(item, str):
            pairs.extend(_parse_pair_str(item, offset=offset))
        elif (pair := _as_int_pair(item)) is not None:
            pairs.append((pair[0] - offset, pair[1] - offset))
        else:
            raise ValueError(f"Invalid bond pair {item!r}: expected 'i-j' string or (i, j) integer pair")
    return pairs


def normalize_bond_specs(spec: str | tuple[int, int] | Sequence[str | tuple[int, int]]) -> list[str]:
    """Normalise ``bond`` / ``unbond`` specs into a flat list of rule strings.

    Accepts a single string (``"M-L"``, ``"1-2,3-4"``), a single 2-int pair
    (``(1, 2)``), or a sequence of strings and/or 2-int pairs.
    """
    if isinstance(spec, str):
        return [part.strip() for part in spec.split(",") if part.strip()]
    single = _as_int_pair(spec)
    if single is not None:
        return [f"{single[0]}-{single[1]}"]
    out: list[str] = []
    for item in spec:
        if isinstance(item, str):
            out.extend(part.strip() for part in item.split(",") if part.strip())
        elif (pair := _as_int_pair(item)) is not None:
            out.append(f"{pair[0]}-{pair[1]}")
        else:
            raise ValueError(f"Invalid bond rule {item!r}: expected a rule string (e.g. 'M-L', '1-2') or (i, j) pair")
    return out
