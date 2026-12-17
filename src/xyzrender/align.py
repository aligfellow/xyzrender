"""Structural alignment and coordinated render-view preparation.

Public entry points used by :mod:`overlay`:

* :func:`align_with_selection` — selector-driven alignment.
* :func:`best_fit_align` — spec-free PCA + ICP fallback.
* :func:`kabsch_with_pivot` — Kabsch with exact pivot coincidence.

:func:`_align_metal_fragments` powers the organometallic auto-path.
"""

from __future__ import annotations

import copy
import itertools
import math
import random
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from xyzgraph import DATA

from xyzrender.selectors import _STATIC_CATEGORIES
from xyzrender.types import ViewPolicy
from xyzrender.utils import (
    RigidTransform,
    axis_angle_matrix,
    kabsch_rotation,
    pca_matrix,
    pca_transform,
    rotation_to_align,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import networkx as nx

    from xyzrender.types import CellData, Molecule, RenderConfig, SceneState


# Cap anchor-permutation enumeration to bound memory + runtime.
_MAX_ANCHOR_CANDIDATES = 1024


# ---------------------------------------------------------------------------
# Geometric primitives
# ---------------------------------------------------------------------------


_GROUP_BUCKETS = ("hal", "pnic", "chal", "noble", "triel", "tetrel")


def _group_key(symbol: str) -> str:
    """Coarse chemical bucket for tiered geometric pairing.

    Metals win over group membership (Sn → ``M``, not ``tetrel``).
    """
    if not symbol or symbol == "*":
        return "*"
    if symbol in _STATIC_CATEGORIES["M"]:
        return "M"
    if symbol in ("C", "H"):
        return symbol
    for cat in _GROUP_BUCKETS:
        if symbol in _STATIC_CATEGORIES[cat]:
            return cat
    return "het"


def _greedy_nn(
    ref_pos: np.ndarray,
    mob_pos: np.ndarray,
    tiers: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[list[int], list[int], float]:
    """Greedy nearest-neighbour pairing in O(N² log N) worst-case time.

    Returns ``(ref_idx, mob_idx, rmsd)``.  *tiers* is an ordered list of
    ``(ref_key, mob_key)`` arrays: pairs whose keys match in tier 1 lock first,
    tier 2 fills remaining slots, and a final element-blind pass mops up
    leftovers.
    """
    n_ref, n_mob = len(ref_pos), len(mob_pos)
    if n_ref == 0 or n_mob == 0:
        return [], [], float("inf")
    work = np.linalg.norm(ref_pos[:, None, :] - mob_pos[None, :, :], axis=-1)
    k = min(n_ref, n_mob)
    pr: list[int] = []
    pm: list[int] = []
    total_sq = 0.0

    def _drain(eligible: np.ndarray) -> None:
        nonlocal total_sq
        active_r = np.nonzero(np.isfinite(eligible).any(axis=1))[0]
        active_c = np.nonzero(np.isfinite(eligible).any(axis=0))[0]
        if active_r.size == 0 or active_c.size == 0:
            return
        sub = eligible[np.ix_(active_r, active_c)]
        nr, nc = sub.shape
        sub_rows = np.arange(nr)
        # Pre-sort each row once with stable tie-breaking so every (row, col) entry is
        # inspected at most once across the entire drain (O(N² log N) worst case even on
        # translated point clouds where all rows initially point to the same nearest column).
        order = np.argsort(sub, axis=1, kind="stable")
        ptr = np.zeros(nr, dtype=np.intp)
        used_col = np.zeros(nc, dtype=bool)
        row_min_col = order[:, 0].copy()
        row_min_val = sub[sub_rows, row_min_col]
        while len(pr) < k:
            ri = int(np.argmin(row_min_val))
            d = row_min_val[ri]
            if not np.isfinite(d):
                return
            cj = int(row_min_col[ri])
            orig_i = int(active_r[ri])
            orig_j = int(active_c[cj])
            pr.append(orig_i)
            pm.append(orig_j)
            total_sq += float(d) ** 2
            work[orig_i, :] = np.inf
            work[:, orig_j] = np.inf
            used_col[cj] = True
            row_min_val[ri] = np.inf
            stale = np.nonzero((row_min_col == cj) & np.isfinite(row_min_val))[0]
            while stale.size:
                ptr[stale] += 1
                exhausted = ptr[stale] >= nc
                if exhausted.any():
                    row_min_val[stale[exhausted]] = np.inf
                    stale = stale[~exhausted]
                    if not stale.size:
                        break
                cand_cols = order[stale, ptr[stale]]
                cand_vals = sub[stale, cand_cols]
                dead = ~np.isfinite(cand_vals)
                if dead.any():
                    row_min_val[stale[dead]] = np.inf
                    stale = stale[~dead]
                    cand_cols = cand_cols[~dead]
                    cand_vals = cand_vals[~dead]
                    if not stale.size:
                        break
                still_used = used_col[cand_cols]
                ready = ~still_used
                if ready.any():
                    r_ready = stale[ready]
                    row_min_col[r_ready] = cand_cols[ready]
                    row_min_val[r_ready] = cand_vals[ready]
                stale = stale[still_used]

    for ref_key, mob_key in tiers or ():
        if len(pr) == k:
            break
        same = ref_key[:, None] == mob_key[None, :]
        _drain(np.where(same, work, np.inf))

    if len(pr) < k:
        _drain(work)

    if not pr:
        return [], [], float("inf")
    return pr, pm, float(np.sqrt(total_sq / len(pr)))


def kabsch_with_pivot(
    ref_pos: np.ndarray,
    mob_pos: np.ndarray,
    ref_indices: list[int],
    mob_indices: list[int],
    pivot_ref_indices: list[int],
    pivot_mob_indices: list[int],
) -> np.ndarray:
    """Kabsch where the pivot centroid coincides exactly; rotation fitted on anchors."""
    pivot_ref = ref_pos[pivot_ref_indices].mean(axis=0)
    pivot_mob = mob_pos[pivot_mob_indices].mean(axis=0)
    anchor_ref = ref_pos[ref_indices] - pivot_ref
    anchor_mob = mob_pos[mob_indices] - pivot_mob
    rot = kabsch_rotation(anchor_mob, anchor_ref, center=False)
    return (mob_pos - pivot_mob) @ rot.T + pivot_ref


# ---------------------------------------------------------------------------
# best_fit_align: spec-free PCA + ICP
# ---------------------------------------------------------------------------


def _icp(
    ref_pos: np.ndarray,
    mob_pos: np.ndarray,
    *,
    max_iter: int = 10,
    tol: float = 1e-6,
    tiers: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ref_mass: np.ndarray | None = None,
    mob_mass: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """ICP: greedy-NN pair → Kabsch (mass-weighted when masses given) → repeat.

    *ref_mass* / *mob_mass* weight the rotation by atomic number so heavy
    atoms pull harder; returned RMSD stays unweighted for seed selection.
    """
    current = mob_pos.copy()
    last_rmsd = rmsd = float("inf")
    for _ in range(max_iter):
        pr, pm, rmsd = _greedy_nn(ref_pos, current, tiers)
        if not pr:
            return current, rmsd
        sub_r = ref_pos[pr]
        sub_m = current[pm]
        if ref_mass is not None and mob_mass is not None:
            w = (ref_mass[pr] + mob_mass[pm]) * 0.5
            wn = w / w.sum()
            t_r = (wn[:, None] * sub_r).sum(axis=0)
            t_m = (wn[:, None] * sub_m).sum(axis=0)
            sw = np.sqrt(w)[:, None]
            rot = kabsch_rotation((sub_m - t_m) * sw, (sub_r - t_r) * sw, center=False)
        else:
            t_r = sub_r.mean(axis=0)
            t_m = sub_m.mean(axis=0)
            rot = kabsch_rotation(sub_m - t_m, sub_r - t_r)
        current = (current - t_m) @ rot.T + t_r
        if abs(last_rmsd - rmsd) < tol:
            break
        last_rmsd = rmsd
    return current, rmsd


def best_fit_align(ref_graph: "nx.Graph", mob_graph: "nx.Graph") -> tuple[np.ndarray, float]:
    """Spec-free best-fit: PCA-orient each graph, mass-weighted tiered ICP from 4 sign-flip seeds."""
    ref_nodes = list(ref_graph.nodes())
    mob_nodes = list(mob_graph.nodes())
    ref_pos = np.array([ref_graph.nodes[n]["position"] for n in ref_nodes], dtype=float)
    mob_pos = np.array([mob_graph.nodes[n]["position"] for n in mob_nodes], dtype=float)
    ref_sym = np.array([ref_graph.nodes[n].get("symbol", "") for n in ref_nodes])
    mob_sym = np.array([mob_graph.nodes[n].get("symbol", "") for n in mob_nodes])
    ref_grp = np.array([_group_key(s) for s in ref_sym])
    mob_grp = np.array([_group_key(s) for s in mob_sym])
    tiers = [(ref_sym, mob_sym), (ref_grp, mob_grp)]
    # Atomic number as a mass proxy — only relative weights matter.
    ref_mass = np.array([float(DATA.s2n.get(s, 1)) for s in ref_sym])
    mob_mass = np.array([float(DATA.s2n.get(s, 1)) for s in mob_sym])
    ref_centroid = ref_pos.mean(axis=0)
    mob_centroid = mob_pos.mean(axis=0)
    r_pca = pca_matrix(ref_pos - ref_centroid)
    m_pca = pca_matrix(mob_pos - mob_centroid)
    rp = (ref_pos - ref_centroid) @ r_pca.T
    mp = (mob_pos - mob_centroid) @ m_pca.T

    best_rmsd = float("inf")
    best_aligned = mp
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        sz = sx * sy  # det = +1
        seed = mp * np.array([sx, sy, sz], dtype=float)
        aligned, rmsd = _icp(rp, seed, tiers=tiers, ref_mass=ref_mass, mob_mass=mob_mass)
        if rmsd < best_rmsd:
            best_rmsd = rmsd
            best_aligned = aligned

    return best_aligned @ r_pca + ref_centroid, best_rmsd


# ---------------------------------------------------------------------------
# Anchor enumeration (used by K-subset Kabsch fallback + _align_metal_fragments)
# ---------------------------------------------------------------------------


def _token_pairings(
    ref_atoms: list[int],
    mob_atoms: list[int],
    cap: int,
) -> list[tuple[list[int], list[int]]]:
    """Up to *cap* K-pairings; permutes the larger side, keeps the smaller whole.

    Samples randomly (fixed seed) when the permutation space exceeds *cap*,
    avoiding lexicographic bias toward early indices.
    """
    n_ref, n_mob = len(ref_atoms), len(mob_atoms)
    if n_ref == 0 or n_mob == 0:
        return []
    ref_smaller = n_ref <= n_mob
    n_small, n_large = (n_ref, n_mob) if ref_smaller else (n_mob, n_ref)

    total = math.perm(n_large, n_small)
    if total <= cap:
        perms: list[tuple[int, ...]] = list(itertools.permutations(range(n_large), n_small))
    else:
        rng = random.Random(0)  # deterministic — alignments must reproduce
        seen: set[tuple[int, ...]] = set()
        perms = []
        while len(perms) < cap:
            p = tuple(rng.sample(range(n_large), n_small))
            if p not in seen:
                seen.add(p)
                perms.append(p)

    if ref_smaller:
        return [(list(ref_atoms), [mob_atoms[j] for j in p]) for p in perms]
    return [([ref_atoms[i] for i in p], list(mob_atoms)) for p in perms]


def _candidate_anchors(
    tokens_ref: list[list[int]],
    tokens_mob: list[list[int]],
) -> list[tuple[list[int], list[int]]]:
    """Cartesian product of per-token pairings, capped by _MAX_ANCHOR_CANDIDATES."""
    per_token = [_token_pairings(r, m, _MAX_ANCHOR_CANDIDATES) for r, m in zip(tokens_ref, tokens_mob, strict=True)]
    sizes = [len(opts) for opts in per_token]
    while math.prod(sizes) > _MAX_ANCHOR_CANDIDATES and max(sizes) > 1:
        i = max(range(len(sizes)), key=lambda k: sizes[k])
        sizes[i] = max(1, sizes[i] // 2)
    per_token = [opts[:s] for opts, s in zip(per_token, sizes, strict=True)]

    return [
        ([n for rp, _ in combo for n in rp], [n for _, mp in combo for n in mp])
        for combo in itertools.product(*per_token)
    ]


def _align_anchored(
    ref_graph: "nx.Graph",
    mob_graph: "nx.Graph",
    tokens_ref: list[list[int]],
    tokens_mob: list[list[int]],
    pivot_token_idx: int | None = None,
) -> tuple[np.ndarray, list[int], list[int], int, float]:
    """Pick the lex-min (rmsd, mismatches) over all candidate anchor pairings.

    RMSD rounded to 1 mÅ so ties break by element match.  *pivot_token_idx*,
    when set, anchors that token's centroid exactly.
    """
    ref_nodes = list(ref_graph.nodes())
    mob_nodes = list(mob_graph.nodes())
    pos_ref = np.array([ref_graph.nodes[n]["position"] for n in ref_nodes], dtype=float)
    pos_mob = np.array([mob_graph.nodes[n]["position"] for n in mob_nodes], dtype=float)
    sym_ref = [ref_graph.nodes[n]["symbol"] for n in ref_nodes]
    sym_mob = [mob_graph.nodes[n]["symbol"] for n in mob_nodes]
    ref_row = {n: i for i, n in enumerate(ref_nodes)}
    mob_row = {n: i for i, n in enumerate(mob_nodes)}

    if pivot_token_idx is not None:
        start = sum(len(t) for t in tokens_ref[:pivot_token_idx])
        size = len(tokens_ref[pivot_token_idx])
        pivot_slice = slice(start, start + size)
    else:
        pivot_slice = None

    candidates = _candidate_anchors(tokens_ref, tokens_mob)
    if not candidates:
        msg = "anchored: no candidate pairings from the supplied tokens"
        raise ValueError(msg)

    best_score: tuple[float, int] = (float("inf"), 0)
    best_rows: tuple[list[int], list[int]] = ([], [])
    best_aligned = pos_mob
    best_rmsd = float("inf")

    for ref_anchors, mob_anchors in candidates:
        r_rows = [ref_row[n] for n in ref_anchors]
        m_rows = [mob_row[n] for n in mob_anchors]
        sub_r = pos_ref[r_rows]
        sub_m = pos_mob[m_rows]
        if pivot_slice is not None:
            t_ref = sub_r[pivot_slice].mean(axis=0)
            t_mob = sub_m[pivot_slice].mean(axis=0)
        else:
            t_ref = sub_r.mean(axis=0)
            t_mob = sub_m.mean(axis=0)
        rot = kabsch_rotation(sub_m - t_mob, sub_r - t_ref, center=False)
        aligned = (pos_mob - t_mob) @ rot.T + t_ref
        _, _, full_rmsd = _greedy_nn(pos_ref, aligned)
        mismatches = sum(1 for r, m in zip(r_rows, m_rows, strict=True) if sym_ref[r] != sym_mob[m])
        score = (round(full_rmsd, 3), mismatches)
        if score < best_score:
            best_score = score
            best_rows = (r_rows, m_rows)
            best_aligned = aligned
            best_rmsd = full_rmsd

    return best_aligned, best_rows[0], best_rows[1], best_score[1], best_rmsd


# ---------------------------------------------------------------------------
# Public: selector-driven alignment
# ---------------------------------------------------------------------------


def align_with_selection(
    ref_graph: "nx.Graph",
    mob_graph: "nx.Graph",
    ref_atoms: list[int] | set[int],
    mob_atoms: list[int] | set[int],
) -> tuple[np.ndarray, list[int], list[int], int, float]:
    """Align *mob* → *ref* on a selector-resolved candidate atom set.

    Metals in both selections → metal-fragment overlay (paired metals
    coincide exactly).  Otherwise tries MCS-on-induced-subgraph and K-subset
    Kabsch, returns the lowest-RMSD candidate.

    Returns ``(aligned_positions, paired_ref_rows, paired_mob_rows, mismatches, full_mol_rmsd)``.
    """
    import logging

    from xyzrender.mcs import find_mcs_mapping

    log = logging.getLogger(__name__)

    ref_atoms = list(ref_atoms)
    mob_atoms = list(mob_atoms)
    if len(ref_atoms) < 3 or len(mob_atoms) < 3:
        msg = (
            f"alignment: selector resolved {len(ref_atoms)} ref / {len(mob_atoms)} "
            "mobile atoms; need ≥ 3 in each for Kabsch"
        )
        raise ValueError(msg)

    # Metals in selection on both sides → metal-fragment wins by construction.
    metals_ref = [n for n in ref_atoms if ref_graph.nodes[n].get("symbol") in DATA.metals]
    metals_mob = [n for n in mob_atoms if mob_graph.nodes[n].get("symbol") in DATA.metals]
    if metals_ref and metals_mob:
        try:
            return _align_metal_fragments(ref_graph, mob_graph, ref_atoms, mob_atoms)
        except ValueError as exc:
            log.debug("metal-fragment path unavailable (%s); falling through", exc)

    # Otherwise: try every applicable strategy and return the lowest-RMSD.
    candidates: list[tuple[np.ndarray, list[int], list[int], int, float]] = []

    # Strategy A: MCS on induced subgraph (with metal pivot when matched).
    mapping = find_mcs_mapping(
        ref_graph.subgraph(ref_atoms),
        mob_graph.subgraph(mob_atoms),
        type_aware=True,
    )
    if mapping is not None:
        g1_ids, g2_ids = mapping
        m_pairs, rest_pairs = [], []
        for a, b in zip(g1_ids, g2_ids, strict=True):
            sa = ref_graph.nodes[a].get("symbol")
            sb = mob_graph.nodes[b].get("symbol")
            (m_pairs if sa in DATA.metals and sb in DATA.metals else rest_pairs).append((a, b))
        if m_pairs and rest_pairs:
            m_ref, m_mob = (list(x) for x in zip(*m_pairs, strict=True))
            r_ref, r_mob = (list(x) for x in zip(*rest_pairs, strict=True))
            candidates.append(
                _align_anchored(
                    ref_graph,
                    mob_graph,
                    [m_ref, r_ref],
                    [m_mob, r_mob],
                    pivot_token_idx=0,
                )
            )
        else:
            candidates.append(
                _align_anchored(
                    ref_graph,
                    mob_graph,
                    [list(g1_ids)],
                    [list(g2_ids)],
                )
            )

    # Strategy B: K-subset Kabsch over the raw selection (catches the
    # isolated-atom case where MCS finds no edges).  Random sampling in
    # _token_pairings handles permutation bias for large selections.
    candidates.append(_align_anchored(ref_graph, mob_graph, [ref_atoms], [mob_atoms]))

    # Pick the candidate with the lowest full-molecule RMSD (index 4 of tuple).
    return min(candidates, key=lambda r: r[4])


# ---------------------------------------------------------------------------
# Metal-fragment overlay (per-M-pairing + ligand-shell + metal pivot)
# ---------------------------------------------------------------------------


def _coord_shell(
    graph: "nx.Graph",
    metals: set[int],
    restrict_to: set[int] | None = None,
) -> list[int]:
    """Non-metal atoms in *graph* bonded to *metals* (optionally restricted)."""
    return [
        n
        for n, d in graph.nodes(data=True)
        if d.get("symbol") not in DATA.metals
        and (restrict_to is None or n in restrict_to)
        and any(nb in metals for nb in graph.neighbors(n))
    ]


def _align_metal_fragments(
    ref_graph: "nx.Graph",
    mob_graph: "nx.Graph",
    sel_ref: list[int] | None = None,
    sel_mob: list[int] | None = None,
) -> tuple[np.ndarray, list[int], list[int], int, float]:
    """Per-M-pairing organometallic overlay with metal-pivot Kabsch.

    Enumerates metal correspondences, narrows ligands to each pair's coord
    shell, fits with the metal centroid as pivot, keeps lowest-RMSD.
    *sel_ref* / *sel_mob* restrict the search (default: all nodes).
    """
    if sel_ref is None:
        sel_ref = list(ref_graph.nodes())
    if sel_mob is None:
        sel_mob = list(mob_graph.nodes())
    sel_ref_set, sel_mob_set = set(sel_ref), set(sel_mob)
    metals_ref = {n for n in sel_ref if ref_graph.nodes[n].get("symbol") in DATA.metals}
    metals_mob = {n for n in sel_mob if mob_graph.nodes[n].get("symbol") in DATA.metals}
    if not metals_ref or not metals_mob:
        msg = "metal-fragment: both selections must contain metal atoms"
        raise ValueError(msg)

    best_score: tuple[float, int] = (float("inf"), 0)
    best_result: tuple[np.ndarray, list[int], list[int], int, float] | None = None
    seen_metal_sets: set[tuple[frozenset[int], frozenset[int]]] = set()
    for m_ref_ids, m_mob_ids in _token_pairings(
        sorted(metals_ref),
        sorted(metals_mob),
        _MAX_ANCHOR_CANDIDATES,
    ):
        pair_key = (frozenset(m_ref_ids), frozenset(m_mob_ids))
        if pair_key in seen_metal_sets:
            continue
        seen_metal_sets.add(pair_key)
        m_ref_set, m_mob_set = set(m_ref_ids), set(m_mob_ids)
        l_ref = _coord_shell(ref_graph, m_ref_set, restrict_to=sel_ref_set)
        l_mob = _coord_shell(mob_graph, m_mob_set, restrict_to=sel_mob_set)
        if not l_ref or not l_mob:
            continue
        # Kabsch needs ≥3 anchors total = |paired metals| + |shared shell|.
        if len(m_ref_ids) + min(len(l_ref), len(l_mob)) < 3:
            continue
        result = _align_anchored(
            ref_graph,
            mob_graph,
            [sorted(m_ref_set), l_ref],
            [sorted(m_mob_set), l_mob],
            pivot_token_idx=0,
        )
        _, _, _, mismatches, rmsd = result
        score = (round(rmsd, 3), mismatches)
        if score < best_score:
            best_score = score
            best_result = result

    if best_result is None:
        msg = "metal-fragment: no viable metal pairing"
        raise ValueError(msg)
    return best_result


STATIC_VIEW = ViewPolicy(ts_priority=True, min_nodes=2)
ROTATION_VIEW = ViewPolicy(real_atoms=False)
SURFACE_VIEW = ViewPolicy()
OVERLAY_VIEW = ViewPolicy(min_nodes=2)
REFERENCE_VIEW = ViewPolicy(min_nodes=2)


def hkl_view_pose(graph: nx.Graph, cell_data: CellData, axis_str: str) -> RigidTransform:
    """Resolve the HKL pose without moving geometry or losing its known matrix."""
    sign = -1.0 if axis_str.startswith("-") else 1.0
    hkl = axis_str[1:] if axis_str.startswith("-") else axis_str
    if not (hkl.isdigit() and len(hkl) == 3):
        msg = f"axis: expected a 3-digit Miller index string (e.g. '111' or '-110'), got {axis_str!r}"
        raise ValueError(msg)
    h, k_idx, l_idx = int(hkl[0]), int(hkl[1]), int(hkl[2])
    v = sign * (h * cell_data.lattice[0] + k_idx * cell_data.lattice[1] + l_idx * cell_data.lattice[2])
    v_norm = float(np.linalg.norm(v))
    if v_norm < 1e-10:
        msg = f"axis [{hkl}] has zero length (h={h}, k={k_idx}, l={l_idx})"
        raise ValueError(msg)
    v = v / v_norm
    rot_view = rotation_to_align(v, np.array([0.0, 0.0, 1.0]))
    node_ids = list(graph.nodes())
    pos = np.array([graph.nodes[i]["position"] for i in node_ids], dtype=float)
    centroid = pos.mean(axis=0)
    return RigidTransform(rot_view, centroid, centroid)


def resolve_frame_rotation(
    reference_atoms: Sequence[tuple[str, tuple[float, float, float]]],
    first_positions: np.ndarray,
    *,
    reference_graph: nx.Graph | None = None,
    known_rotation: np.ndarray | None = None,
    auto_orient: bool = True,
) -> np.ndarray | None:
    """Choose an explicit reference, requested PCA or retained view once.

    Reference display centroids do not participate in the physical atom join.
    Mode callers retain their own explicit frame-centering policy.
    """
    if reference_graph is not None:
        real = [data for _, data in reference_graph.nodes(data=True) if data.get("symbol") != "*"]
        if len(real) != len(reference_atoms):
            raise ValueError(
                "Trajectory reference orientation requires the reference graph and source frame "
                "to have the same atom count"
            )
        if [data.get("symbol") for data in real] != [symbol for symbol, _ in reference_atoms]:
            raise ValueError("Trajectory reference graph and source frame must use the same atom order")
        return kabsch_rotation(
            np.array([point for _, point in reference_atoms]), np.array([data["position"] for data in real])
        )
    return pca_matrix(first_positions) if auto_orient else known_rotation


def prepare_view(
    mol: Molecule,
    cfg: RenderConfig,
    policy: ViewPolicy = STATIC_VIEW,
    *,
    state: SceneState | None = None,
    tilt_degrees: float | None = None,
) -> RigidTransform | None:
    """Consume an automatic-view request and return its applied known pose.

    The caller owns the model, config, and runtime scene state. On return
    geometry, cell, vector origins/directions, pore centroids and source
    registration agree. Projection and frame workers consume this view without
    auto-orientation.
    """
    requested = cfg.auto_orient
    cfg.auto_orient = False
    if state is not None and state.protein_data is not None:
        if not requested:
            return None
        pose = state.protein_data.pca_pose(
            mol.graph,
            state.protein_pose,
            use_focus=bool(cfg.protein_focus),
            tilt_degrees=tilt_degrees,
        )
        if pose is None:
            return None
        apply_view(mol, cfg, pose, state=state)
        return pose
    if not requested or len(mol.graph) < policy.min_nodes:
        return None

    nodes = list(mol.graph)
    positions = np.array([mol.graph.nodes[node]["position"] for node in nodes], dtype=float)
    mask = np.array([mol.graph.nodes[node]["symbol"] != "*" for node in nodes]) if policy.real_atoms else None
    pairs = None
    if policy.ts_priority:
        pairs = list(cfg.ts_bonds) + [(u, v) for u, v, edge in mol.graph.edges(data=True) if edge.get("TS")]
        rows = {node: row for row, node in enumerate(nodes)}
        pairs = [(rows[first], rows[second]) for first, second in pairs]
    pose = pca_transform(positions, pairs or None, fit_mask=mask)
    if tilt_degrees is not None:
        tilt = axis_angle_matrix(np.array([1.0, 0.0, 0.0]), tilt_degrees)
        pose = RigidTransform(tilt @ pose.rotation, pose.source_center, pose.target_center)

    apply_view(mol, cfg, pose, positions=positions, state=state)
    return pose


_ROT_AXES: dict[str, np.ndarray] = {
    "x": np.array([1.0, 0.0, 0.0]),
    "y": np.array([0.0, 1.0, 0.0]),
    "z": np.array([0.0, 0.0, 1.0]),
}


def parse_camera_rotation(spec: str | Sequence[str]) -> np.ndarray:
    """Parse camera-space rotation spec(s) such as ``"x:-30,y:20"`` into a 3x3 matrix.

    Steps are composed left-to-right in screen/camera coordinates (``x`` right,
    ``y`` up, ``z`` out of screen): ``"x:-30,y:20"`` tilts ``-30°`` around
    screen ``x`` first, then turns ``+20°`` around screen ``y``.
    """
    raw_items = [spec] if isinstance(spec, str) else list(spec)
    tokens: list[str] = []
    for item in raw_items:
        for part in str(item).split(","):
            s = part.strip()
            if s:
                tokens.append(s)
    if not tokens:
        raise ValueError("rot spec cannot be empty (expected e.g. 'x:-30' or 'x:-30,y:20')")

    rot_mat = np.eye(3, dtype=float)
    for tok in tokens:
        if ":" not in tok:
            msg = f"Invalid rot token {tok!r} (expected AXIS:DEG such as 'x:-30' or 'y:90')"
            raise ValueError(msg)
        axis_str, deg_str = tok.split(":", 1)
        axis = _ROT_AXES.get(axis_str.strip().lower())
        if axis is None:
            msg = f"Invalid rot axis {axis_str!r} in {tok!r} (expected x, y, or z)"
            raise ValueError(msg)
        try:
            deg = float(deg_str.strip())
        except ValueError:
            msg = f"Invalid rot angle {deg_str!r} in {tok!r} (must be a finite number in degrees)"
            raise ValueError(msg) from None
        if not np.isfinite(deg):
            msg = f"Invalid rot angle {deg_str!r} in {tok!r} (must be finite)"
            raise ValueError(msg)
        if deg != 0.0:
            rot_mat = axis_angle_matrix(axis, deg) @ rot_mat
    return rot_mat


def apply_camera_rotation(
    mol: Molecule,
    cfg: RenderConfig,
    rot: str | Sequence[str],
    *,
    pivot: np.ndarray | None = None,
    state: SceneState | None = None,
) -> RigidTransform:
    """Apply a post-orientation camera-space rotation to *mol* and companion geometry."""
    rot_mat = parse_camera_rotation(rot)
    if pivot is not None:
        center = np.asarray(pivot, dtype=float)
    else:
        pts = [d["position"] for _, d in mol.graph.nodes(data=True) if d.get("symbol") != "*"]
        center = np.mean(pts, axis=0) if pts else np.zeros(3, dtype=float)
    pose = RigidTransform(rot_mat, center, center)
    apply_view(mol, cfg, pose, state=state)
    return pose


def apply_view(
    mol: Molecule,
    cfg: RenderConfig,
    pose: RigidTransform,
    *,
    positions: np.ndarray | None = None,
    state: SceneState | None = None,
) -> None:
    """Apply a resolved camera, reference or Miller view to all owned geometry."""
    mol._apply_pose(pose, positions=positions)
    if state is not None and state.cell_data is not None and state.cell_data is not mol.cell_data:
        pose.apply_cell(state.cell_data)
    apply_companion_pose(cfg, pose, state=state)
    cfg.auto_orient = False
    mol.oriented = True


def apply_companion_pose(
    cfg: RenderConfig,
    pose: RigidTransform,
    *,
    state: SceneState | None = None,
) -> None:
    """Move attached points/directions without mutating baseline records.

    The caller owns *cfg* and *state*. New vector records and pore-coordinate
    lists let frame tasks share an untransformed baseline safely.
    """
    cfg.vectors = [
        replace(vector, origin=pose.points(vector.origin), vector=pose.directions(vector.vector))
        for vector in cfg.vectors
    ]
    if state is None:
        return
    if state.pore_centroids:
        state.pore_centroids = [tuple(point) for point in pose.points(np.array(state.pore_centroids))]
    if state.hull_vertex_sets:
        state.hull_vertex_sets = [
            [tuple(point) for point in pose.points(np.array(verts, dtype=float))] for verts in state.hull_vertex_sets
        ]
    if state.protein_data is not None:
        state.protein_pose = pose if state.protein_pose is None else state.protein_pose.then(pose)
    if state.overlay_proteins:
        state.overlay_proteins = [
            (prot, pose if ov_pose is None else ov_pose.then(pose), ov_cfg)
            for prot, ov_pose, ov_cfg in state.overlay_proteins
        ]


def canonical_frame_scene(
    cfg: RenderConfig,
    state: SceneState,
    reference_pose: RigidTransform,
) -> tuple[RenderConfig, SceneState]:
    """Own fixed reference geometry in canonical axes before frame viewing.

    Source cells already use canonical axes. A configured fallback cell and
    fixed points/directions arrive in the admitted reference model's view.
    """
    out_cfg = copy.copy(cfg)
    out_state = copy.copy(state)
    out_state.cell_data = copy.deepcopy(state.cell_data)
    inverse = reference_pose.inverse()
    apply_companion_pose(out_cfg, inverse, state=out_state)
    if out_state.cell_data is not None:
        inverse.apply_cell(out_state.cell_data)
    return out_cfg, out_state


# ---------------------------------------------------------------------------
# Partial & reordered volumetric cube registration
# ---------------------------------------------------------------------------


class CubeRegistration(NamedTuple):
    """Rigid alignment of a volumetric cube's atom header onto a full molecular source."""

    transform: RigidTransform
    is_partial: bool
    n_matched: int
    n_cube: int
    n_source: int
    rmsd: float
    mode: str  # "exact" | "ordered_fit" | "in_place" | "translated" | "rotated" | "source_frame"
    n_symmetric: int = 1
    heavy_only: bool = False


def _match_points_by_element(
    q_pos: np.ndarray,
    q_sym: tuple[str, ...],
    p_pos: np.ndarray,
    p_sym: tuple[str, ...],
    tol: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """One-to-one nearest same-element spatial match within *tol* (Å)."""
    if len(q_pos) == 0 or len(p_pos) == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, float("inf")
    q_min = q_pos.min(axis=0) - tol
    q_max = q_pos.max(axis=0) + tol
    in_box = np.all((p_pos >= q_min) & (p_pos <= q_max), axis=1)
    if not in_box.any():
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, float("inf")
    box_idx = np.nonzero(in_box)[0]
    p_sub = p_pos[box_idx]
    p_sub_sym = [p_sym[i] for i in box_idx.tolist()]

    tol2 = tol * tol
    q_matched: list[int] = []
    p_matched: list[int] = []
    sq_dists: list[float] = []

    q_by_el: dict[str, list[int]] = {}
    for i, s in enumerate(q_sym):
        q_by_el.setdefault(s, []).append(i)
    p_by_el: dict[str, list[int]] = {}
    for loc_i, s in enumerate(p_sub_sym):
        p_by_el.setdefault(s, []).append(loc_i)

    for el, qi_list in q_by_el.items():
        pi_list = p_by_el.get(el)
        if not pi_list:
            continue
        qa = q_pos[qi_list]
        pa = p_sub[pi_list]
        d2 = np.sum((qa[:, None, :] - pa[None, :, :]) ** 2, axis=2)
        rows, cols = np.nonzero(d2 <= tol2)
        if rows.size == 0:
            continue
        order = np.argsort(d2[rows, cols])
        used_q: set[int] = set()
        used_p: set[int] = set()
        for k in order.tolist():
            r_i, c_i = int(rows[k]), int(cols[k])
            if r_i in used_q or c_i in used_p:
                continue
            used_q.add(r_i)
            used_p.add(c_i)
            q_matched.append(qi_list[r_i])
            p_matched.append(int(box_idx[pi_list[c_i]]))
            sq_dists.append(float(d2[r_i, c_i]))

    if not q_matched:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, float("inf")
    rmsd = math.sqrt(sum(sq_dists) / len(sq_dists))
    return np.array(q_matched, dtype=np.intp), np.array(p_matched, dtype=np.intp), rmsd


def _frame_from_triple(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray | None:
    """Right-handed orthonormal frame ``[e1, e2, e3]`` (``det == +1``) from 3 non-collinear points."""
    u = b - a
    nu = float(np.linalg.norm(u))
    if nu < 1e-6:
        return None
    e1 = u / nu
    w = np.cross(e1, c - a)
    nw = float(np.linalg.norm(w))
    if nw < 1e-6:
        return None
    e3 = w / nw
    e2 = np.cross(e3, e1)
    return np.column_stack((e1, e2, e3))


def _select_anchor_triples(
    q_pos: np.ndarray,
    q_sym: tuple[str, ...],
    p_sym: tuple[str, ...],
    max_triples: int = 2,
) -> list[tuple[int, int, int]]:
    """Pick up to *max_triples* well-conditioned, rare-element non-collinear triples in *q_pos*."""
    n = len(q_pos)
    if n < 3:
        return []
    counts = Counter(p_sym)
    # Exclude query atoms whose element is absent from target; sort remaining by target rarity then centrality
    centroid = q_pos.mean(axis=0)
    rad = np.linalg.norm(q_pos - centroid, axis=1)
    order = sorted(
        (i for i in range(n) if counts.get(q_sym[i], 0) > 0),
        key=lambda i: (counts[q_sym[i]], float(rad[i])),
    )
    if len(order) < 3:
        return []
    pool = order[: min(len(order), 24)]
    span = float(np.linalg.norm(q_pos.max(axis=0) - q_pos.min(axis=0)))
    target_d = min(max(span * 0.45, 2.0), 12.0)

    triples: list[tuple[int, int, int]] = []
    used: set[int] = set()
    for _ in range(max_triples):
        cand_pool = [i for i in pool if i not in used]
        if len(cand_pool) < 3:
            cand_pool = pool
        best_score = float("inf")
        best_t: tuple[int, int, int] | None = None
        for idx_i, a in enumerate(cand_pool[:12]):
            for idx_j in range(idx_i + 1, len(cand_pool)):
                b = cand_pool[idx_j]
                dab = float(np.linalg.norm(q_pos[b] - q_pos[a]))
                if dab < 1.0:
                    continue
                for idx_k in range(idx_j + 1, len(cand_pool)):
                    c = cand_pool[idx_k]
                    dac = float(np.linalg.norm(q_pos[c] - q_pos[a]))
                    dbc = float(np.linalg.norm(q_pos[c] - q_pos[b]))
                    if dac < 1.0 or dbc < 1.0:
                        continue
                    area = 0.5 * float(np.linalg.norm(np.cross(q_pos[b] - q_pos[a], q_pos[c] - q_pos[a])))
                    if area < 0.35:
                        continue
                    rarity = counts.get(q_sym[a], 10**6) + counts.get(q_sym[b], 10**6) + counts.get(q_sym[c], 10**6)
                    geom = abs(dab - target_d) + abs(dac - target_d) + abs(dbc - target_d)
                    score = rarity * 2.0 + geom - min(area, 6.0)
                    if score < best_score:
                        best_score = score
                        best_t = (a, b, c)
        if best_t is None or best_t in triples:
            break
        triples.append(best_t)
        used.update(best_t)
    return triples


def _dedup_placements(
    candidates: list[tuple[np.ndarray, np.ndarray, int, float]],
    q_pos: np.ndarray,
    *,
    pos_tol: float = 0.25,
) -> list[tuple[np.ndarray, np.ndarray, int, float]]:
    """Deduplicate rigid placements by max atom-wise displacement (preserving symmetry-distinct rotations)."""
    unique: list[tuple[np.ndarray, np.ndarray, int, float]] = []
    # Sort best match count desc, then lowest RMSD
    for rot, trans, n_m, rmsd in sorted(candidates, key=lambda x: (-x[2], x[3])):
        mapped = q_pos @ rot.T + trans
        is_dup = False
        for u_rot, u_trans, _, _ in unique:
            if float(np.max(np.linalg.norm(mapped - (q_pos @ u_rot.T + u_trans), axis=1))) < pos_tol:
                is_dup = True
                break
        if not is_dup:
            unique.append((rot, trans, n_m, rmsd))
    return unique


def _find_translated_matches(
    q_pos: np.ndarray,
    q_sym: tuple[str, ...],
    p_pos: np.ndarray,
    p_sym: tuple[str, ...],
    tol: float,
    min_matched: int,
) -> list[tuple[np.ndarray, np.ndarray, int, float]]:
    """Find pure-translation alignments (``R = I``) matching at least *min_matched* atoms."""
    counts = Counter(p_sym)
    anchors = sorted(
        (i for i in range(len(q_pos)) if counts.get(q_sym[i], 0) > 0),
        key=lambda i: counts[q_sym[i]],
    )
    if not anchors:
        return []
    eye = np.eye(3, dtype=float)
    found: list[tuple[np.ndarray, np.ndarray, int, float]] = []
    # Try up to 2 distinct anchors so a single unmatched capping atom cannot mask a valid translation
    for a in anchors[:2]:
        idx_a = np.array([i for i, s in enumerate(p_sym) if s == q_sym[a]], dtype=np.intp)
        shifts = p_pos[idx_a] - q_pos[a]

        if len(q_pos) >= 2:
            # Pick farthest companion atom whose element exists in target
            other = [i for i in anchors if i != a]
            if other:
                b = max(other, key=lambda i: float(np.linalg.norm(q_pos[i] - q_pos[a])))
                idx_b = np.array([i for i, s in enumerate(p_sym) if s == q_sym[b]], dtype=np.intp)
                pb = p_pos[idx_b]
                qb_shifted = q_pos[b] + shifts
                tol2 = tol * tol
                keep = np.zeros(len(shifts), dtype=bool)
                for s0 in range(0, len(shifts), 256):
                    chunk = qb_shifted[s0 : s0 + 256]
                    d2 = np.sum((chunk[:, None, :] - pb[None, :, :]) ** 2, axis=2)
                    keep[s0 : s0 + 256] = d2.min(axis=1) <= tol2
                shifts = shifts[keep]
        for dt in shifts:
            qi, pi, _ = _match_points_by_element(q_pos + dt, q_sym, p_pos, p_sym, tol)
            if len(qi) >= min_matched:
                dt_ref = (p_pos[pi] - q_pos[qi]).mean(axis=0)
                rmsd_ref = float(np.sqrt(np.mean(np.sum((q_pos[qi] + dt_ref - p_pos[pi]) ** 2, axis=1))))
                found.append((eye, dt_ref, len(qi), rmsd_ref))
        if found:
            break
    return _dedup_placements(found, q_pos)


def _find_rotated_matches(
    q_pos: np.ndarray,
    q_sym: tuple[str, ...],
    p_pos: np.ndarray,
    p_sym: tuple[str, ...],
    tol: float,
    min_matched: int,
    *,
    max_tri_evals: int = 4096,
) -> list[tuple[np.ndarray, np.ndarray, int, float]]:
    """Find proper rigid alignments (``det R == +1``) via rare-element anchor-triangle hashing."""
    triples = _select_anchor_triples(q_pos, q_sym, p_sym, max_triples=2)
    if not triples:
        return []
    el_indices: dict[str, np.ndarray] = {}
    for s in set(q_sym):
        el_indices[s] = np.array([i for i, ps in enumerate(p_sym) if ps == s], dtype=np.intp)

    # Probe atoms for microsecond rejection of false triangles before full element match
    probe_tol2 = (tol * 2.5) ** 2
    found: list[tuple[np.ndarray, np.ndarray, int, float]] = []

    for a, b, c in triples:
        tri_evals = 0
        fq = _frame_from_triple(q_pos[a], q_pos[b], q_pos[c])
        if fq is None:
            continue
        ia_all = el_indices.get(q_sym[a], np.empty(0, dtype=np.intp))
        ib_all = el_indices.get(q_sym[b], np.empty(0, dtype=np.intp))
        ic_all = el_indices.get(q_sym[c], np.empty(0, dtype=np.intp))
        if ia_all.size == 0 or ib_all.size == 0 or ic_all.size == 0:
            continue

        dab = float(np.linalg.norm(q_pos[b] - q_pos[a]))
        dac = float(np.linalg.norm(q_pos[c] - q_pos[a]))
        dbc = float(np.linalg.norm(q_pos[c] - q_pos[b]))
        pa_all, pb_all, pc_all = p_pos[ia_all], p_pos[ib_all], p_pos[ic_all]

        rem = [i for i in range(len(q_pos)) if i not in (a, b, c)]
        probes = rem[:: max(1, len(rem) // 4)][:4]
        probe_pos = q_pos[probes] if probes else None
        probe_targets = [p_pos[el_indices[q_sym[i]]] for i in probes] if probes else []

        # Chunk over ia_all to keep peak memory small even for 5,000+ atom structures
        for s0 in range(0, len(ia_all), 256):
            if tri_evals >= max_tri_evals:
                break
            pa_chunk = pa_all[s0 : s0 + 256]
            d_ab_mat = np.linalg.norm(pa_chunk[:, None, :] - pb_all[None, :, :], axis=2)
            r_ab, c_ab = np.nonzero(np.abs(d_ab_mat - dab) <= tol)
            if r_ab.size == 0:
                continue
            d_ac_mat = np.linalg.norm(pa_chunk[:, None, :] - pc_all[None, :, :], axis=2)
            ac_mask = np.abs(d_ac_mat - dac) <= tol

            for r_i, c_i in zip(r_ab.tolist(), c_ab.tolist(), strict=True):
                if tri_evals >= max_tri_evals:
                    break
                cand_c = np.nonzero(ac_mask[r_i])[0]
                if cand_c.size == 0:
                    continue
                pa_v = pa_chunk[r_i]
                pb_v = pb_all[c_i]
                d_bc_sub = np.linalg.norm(pc_all[cand_c] - pb_v, axis=1)
                good_c = cand_c[np.abs(d_bc_sub - dbc) <= tol]
                ia_g = int(ia_all[s0 + r_i])
                ib_g = int(ib_all[c_i])
                if ia_g == ib_g:
                    continue
                for ci_loc in good_c.tolist():
                    ic_g = int(ic_all[ci_loc])
                    if ic_g in (ia_g, ib_g):
                        continue
                    tri_evals += 1
                    fp = _frame_from_triple(pa_v, pb_v, pc_all[ci_loc])
                    if fp is None:
                        continue
                    rot = fp @ fq.T  # det == +1 guaranteed
                    trans = pa_v - rot @ q_pos[a]

                    if probe_pos is not None:
                        mapped_p = probe_pos @ rot.T + trans
                        hits = 0
                        for m_pt, p_el_pts in zip(mapped_p, probe_targets, strict=True):
                            if len(p_el_pts) and float(np.min(np.sum((p_el_pts - m_pt) ** 2, axis=1))) <= probe_tol2:
                                hits += 1
                        if hits < max(1, len(probes) // 2):
                            continue

                    qi, pi, _ = _match_points_by_element(q_pos @ rot.T + trans, q_sym, p_pos, p_sym, tol * 1.5)
                    if len(qi) >= min_matched:
                        # Final Kabsch refinement on all matched atoms (proper rotation, det == +1)
                        qm, pm = q_pos[qi], p_pos[pi]
                        qc, pc = qm.mean(axis=0), pm.mean(axis=0)
                        rot_ref = kabsch_rotation(qm - qc, pm - pc)
                        trans_ref = pc - rot_ref @ qc
                        qi2, _, rmsd_ref = _match_points_by_element(
                            q_pos @ rot_ref.T + trans_ref, q_sym, p_pos, p_sym, tol * 1.5
                        )
                        if len(qi2) >= min_matched and rmsd_ref <= tol * 1.5:
                            found.append((rot_ref, trans_ref, len(qi2), rmsd_ref))
        if found:
            break

    return _dedup_placements(found, q_pos)


def register_cube_to_source(
    cube_atoms: Sequence[tuple[str, tuple[float, float, float]]],
    source_atoms: Sequence[tuple[str, tuple[float, float, float]]],
    *,
    allow_single_dummy: bool = False,
) -> CubeRegistration:
    """Register a full, reordered, or partial volumetric cube onto *source_atoms*.

    Handles:
    - Exact ordered full match (zero-cost fast path, preserves collinear roll).
    - Reordered full cubes or partial fragments (e.g. carved pocket + ligand NCI/MO cubes,
      tolerating protonation / capping-H differences by matching heavy atoms first).
    - In-place, pure-translation (recentered), and proper-rotation (``det R == +1``) fits.
    - Detection of symmetry-equivalent orientations or duplicate sites.
    """
    n_cube, n_src = len(cube_atoms), len(source_atoms)
    identity = RigidTransform(np.eye(3, dtype=float), np.zeros(3, dtype=float), np.zeros(3, dtype=float))
    if n_cube == 0 or n_src == 0:
        return CubeRegistration(identity, False, n_cube, n_cube, n_src, 0.0, "exact")

    c_sym = tuple(s for s, _ in cube_atoms)
    s_sym = tuple(s for s, _ in source_atoms)
    c_pos = np.array([p for _, p in cube_atoms], dtype=float)
    s_pos = np.array([p for _, p in source_atoms], dtype=float)
    c_cent = c_pos.mean(axis=0)

    # Fast path 1: same atom count and element order
    legacy_fit: tuple[RigidTransform, float] | None = None
    if n_cube == n_src and c_sym == s_sym:
        if np.allclose(c_pos, s_pos, atol=1e-6, rtol=0):
            return CubeRegistration(identity, False, n_cube, n_cube, n_src, 0.0, "exact")
        reg = RigidTransform.fit(c_pos, s_pos)
        fit_rmsd = float(np.sqrt(np.mean(np.sum((reg.points(c_pos) - s_pos) ** 2, axis=1))))
        if fit_rmsd < 0.5:
            return CubeRegistration(reg, False, n_cube, n_cube, n_src, fit_rmsd, "ordered_fit")
        legacy_fit = (reg, fit_rmsd)

    # Match heavy atoms first so protonation / link-H differences never break alignment
    q_h_idx = [i for i, s in enumerate(c_sym) if s != "H"]
    p_h_idx = [i for i, s in enumerate(s_sym) if s != "H"]
    use_heavy = len(q_h_idx) >= 3 and len(p_h_idx) >= 3
    q_pos = c_pos[q_h_idx] if use_heavy else c_pos
    q_sym = tuple(c_sym[i] for i in q_h_idx) if use_heavy else c_sym
    p_pos = s_pos[p_h_idx] if use_heavy else s_pos
    p_sym = tuple(s_sym[i] for i in p_h_idx) if use_heavy else s_sym
    min_matched = max(min(3, len(q_pos)), math.ceil(0.80 * len(q_pos)))

    # Tier A: In-place subset match (R = I, t = 0) — zero rotational/symmetry ambiguity
    for tol in (0.10, 0.25):
        qi, pi, rmsd = _match_points_by_element(q_pos, q_sym, p_pos, p_sym, tol)
        if len(qi) >= min_matched and rmsd <= tol:
            max_d = float(np.max(np.linalg.norm(q_pos[qi] - p_pos[pi], axis=1)))
            if max_d < 0.05 or len(qi) < 3:
                return CubeRegistration(
                    identity, True, len(qi), len(q_pos), len(p_pos), rmsd, "in_place", heavy_only=use_heavy
                )
            qm, pm = q_pos[qi], p_pos[pi]
            qc, pc = qm.mean(axis=0), pm.mean(axis=0)
            # Guard collinear matched subsets: Kabsch roll is undefined for rank-1 geometry, so translate only.
            svals = np.linalg.svd(qm - qc, compute_uv=False)
            rot = kabsch_rotation(qm - qc, pm - pc) if (len(svals) >= 2 and svals[1] > 0.3) else np.eye(3, dtype=float)
            reg_t = RigidTransform(rot, qc, pc)
            rmsd_r = float(np.sqrt(np.mean(np.sum((reg_t.points(qm) - pm) ** 2, axis=1))))
            return CubeRegistration(
                reg_t, True, len(qi), len(q_pos), len(p_pos), rmsd_r, "in_place", heavy_only=use_heavy
            )

    # Tier B: Pure translation (R = I, t = dt) — handles recentered cubes without spinning symmetric rings
    for tol in (0.10, 0.25):
        t_matches = _find_translated_matches(q_pos, q_sym, p_pos, p_sym, tol, min_matched)
        if t_matches:
            best_n, best_rmsd = t_matches[0][2], t_matches[0][3]
            tied = [m for m in t_matches if m[2] == best_n and m[3] <= best_rmsd + 0.02]
            best = min(tied, key=lambda m: float(np.linalg.norm(m[1])))
            reg_t = RigidTransform(best[0], c_cent, c_cent + best[1])
            return CubeRegistration(
                reg_t, True, best[2], len(q_pos), len(p_pos), best[3], "translated", len(tied), heavy_only=use_heavy
            )

    # Tier C: Arbitrary proper 3D rotation + translation (det R == +1)
    rot_sets: list[tuple[np.ndarray, tuple[str, ...], np.ndarray, tuple[str, ...], int, bool]] = [
        (q_pos, q_sym, p_pos, p_sym, min_matched, use_heavy)
    ]
    # If heavy atoms were collinear (e.g. CH3-CN), retry with all atoms so H's can resolve roll
    if use_heavy and len(c_pos) > len(q_pos):
        rot_sets.append((c_pos, c_sym, s_pos, s_sym, max(3, math.ceil(0.80 * len(c_pos))), False))

    for qp, qs, pp, ps, req, is_heavy in rot_sets:
        if len(qp) < 3:
            continue
        for tol in (0.12, 0.25):
            r_matches = _find_rotated_matches(qp, qs, pp, ps, tol, req)
            if r_matches:
                best_n, best_rmsd = r_matches[0][2], r_matches[0][3]
                tied = [m for m in r_matches if m[2] == best_n and m[3] <= best_rmsd + 0.02]
                # Break ties deterministically: smallest rotation angle (max trace), then smallest shift
                best = min(tied, key=lambda m: (-float(np.trace(m[0])), float(np.linalg.norm(m[1]))))
                rot, trans, n_m, rmsd = best
                reg_t = RigidTransform(rot, c_cent, c_cent @ rot.T + trans)
                return CubeRegistration(
                    reg_t, True, n_m, len(qp), len(pp), rmsd, "rotated", len(tied), heavy_only=is_heavy
                )

    # Legacy fallback for same-size ordered external cubes that weren't geometrically congruent
    if legacy_fit is not None:
        return CubeRegistration(legacy_fit[0], False, n_cube, n_cube, n_src, legacy_fit[1], "ordered_fit")

    # Protein volumetric grids sometimes carry a single placeholder dummy atom in the PDB frame
    if allow_single_dummy and n_cube == 1:
        return CubeRegistration(identity, True, 0, 1, n_src, 0.0, "source_frame")

    msg = (
        f"Could not align volumetric cube ({n_cube} atoms) onto molecular source ({n_src} atoms); "
        "ensure the cube matches the full structure or a rigid fragment of it"
    )
    raise ValueError(msg)
