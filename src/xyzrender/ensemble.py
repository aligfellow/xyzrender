"""Ensemble overlay: align and merge multiple conformers into one graph.

Frames from a multi-frame trajectory are RMSD-aligned onto a reference frame
using the shared Kabsch algorithm from :mod:`xyzrender.overlay`.  The merged
graph can optionally apply per-conformer colours and opacity.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import numpy as np

from xyzrender.merge import (
    _Z_NUDGE,
    merge_aromatic_rings,
    stamp_structure_edges,
    stamp_structure_nodes,
)
from xyzrender.overlay import _node_list
from xyzrender.utils import RigidTransform

if TYPE_CHECKING:
    import networkx as nx

    from xyzrender.types import EnsembleFrames


def align(
    frames: list[dict],
    *,
    reference_frame: int = 0,
    align_atoms: list[int] | None = None,
) -> list[np.ndarray]:
    """Align all trajectory *frames* onto *reference_frame*.

    Parameters
    ----------
    frames:
        List of ``{"symbols": [...], "positions": [[x,y,z], ...]}`` dicts as
        returned by :func:`xyzrender.readers.load_trajectory_frames`.
    reference_frame:
        Index of the reference frame.  All other frames are RMSD-aligned
        onto this frame via the Kabsch algorithm.
    align_atoms:
        Optional 0-indexed atom indices to fit on (min 3).  When given, only
        these atoms contribute to the Kabsch fit; the rotation is applied to
        all atoms.

    Returns
    -------
    list of np.ndarray
        One array per frame with aligned 3-D positions, in the same order as
        *frames*.  The reference frame positions are returned unchanged.
    """
    positions = [np.asarray(frame["positions"], dtype=float) for frame in frames]
    poses = _alignment_poses(positions, reference_frame=reference_frame, align_atoms=align_atoms)
    return [pose.points(pos) for pos, pose in zip(positions, poses, strict=True)]


def _alignment_poses(
    positions: list[np.ndarray] | np.ndarray,
    *,
    reference_frame: int = 0,
    align_atoms: list[int] | None = None,
) -> list[RigidTransform]:
    """Fit position arrays while retaining each known source/target center."""
    if len(positions) == 0:
        msg = "ensemble.align: no frames provided"
        raise ValueError(msg)
    if not (0 <= reference_frame < len(positions)):
        msg = f"ensemble.align: reference_frame {reference_frame} out of range for {len(positions)} frames"
        raise ValueError(msg)

    ref_pos = positions[reference_frame]
    poses = []
    for idx, pos in enumerate(positions):
        if pos.shape != ref_pos.shape:
            msg = f"ensemble.align: frame {idx} has shape {pos.shape}, expected {ref_pos.shape} from reference frame"
            raise ValueError(msg)
        if idx == reference_frame:
            poses.append(RigidTransform(np.eye(3), np.zeros(3), np.zeros(3)))
            continue
        if align_atoms is not None:
            if len(align_atoms) < 3:
                msg = "kabsch_align: align_atoms must contain at least 3 indices to define a plane"
                raise ValueError(msg)
            for atom in align_atoms:
                if not (0 <= atom < len(ref_pos)):
                    msg = f"kabsch_align: align_atoms index {atom} out of range for {len(ref_pos)} atoms"
                    raise ValueError(msg)
            poses.append(RigidTransform.fit(pos[align_atoms], ref_pos[align_atoms]))
        else:
            poses.append(RigidTransform.fit(pos, ref_pos))
    return poses


def _move_ensemble(
    ensemble: EnsembleFrames,
    pose: RigidTransform,
    reference_graph: nx.Graph,
) -> EnsembleFrames:
    """Move owned frame geometry while the caller moves its reference once.

    Canonical sources remain shared. Non-reference graphs, including centroid
    companions and cell metadata, receive this same known rigid motion.
    """
    result = copy.copy(ensemble)
    result.positions = pose.points(ensemble.positions)
    result._poses = tuple(frame_pose.then(pose) for frame_pose in ensemble._poses)
    if ensemble.conformer_graphs is not None:
        result.conformer_graphs = []
        for idx, graph in enumerate(ensemble.conformer_graphs):
            if idx == ensemble.reference_idx:
                result.conformer_graphs.append(reference_graph)
            else:
                owned_graph = copy.deepcopy(graph)
                pose.apply(owned_graph)
                result.conformer_graphs.append(owned_graph)
    return result


def merge_graphs(
    reference_graph: nx.Graph,
    aligned_positions: list[np.ndarray] | np.ndarray,  # list or (n_conformers, n_atoms, 3)
    *,
    conformer_colors: list[str | None] | None = None,
    conformer_opacities: list[float | None] | None = None,
    conformer_graphs: list[nx.Graph] | None = None,
    z_nudge: bool = True,
    _reference_idx: int = 0,
) -> nx.Graph:
    """Merge *reference_graph* with additional conformers into a single graph.

    Parameters
    ----------
    reference_graph:
        Graph used for every conformer when *conformer_graphs* is not given.
    aligned_positions:
        One (N, 3) position array per frame (including reference).
    conformer_colors, conformer_opacities:
        Optional per-conformer overrides (one value per frame, including the
        reference).  The reference frame's values are ignored (uses CPK / full
        opacity).  Non-reference atoms get ``structure_color`` /
        ``structure_opacity`` node attributes and bonds get the matching
        ``bond_color_override`` edge attribute (30 % darkened).
    conformer_graphs:
        Optional per-frame graphs (one per frame, including reference).  When
        given, each conformer uses its own graph's edges instead of copying
        the reference frame's edges.  Useful for trajectories where bonding
        or NCI interactions differ between frames.
    _reference_idx:
        Internal source-frame reference. Its atoms retain their IDs in display
        slot zero; other frames follow in source order. Nodes retain the source
        row as ``frame_index`` while ``molecule_index`` identifies display slots.
    """
    import networkx as nx

    if len(aligned_positions) == 0:
        msg = "ensemble.merge_graphs: aligned_positions must contain at least one frame"
        raise ValueError(msg)

    n_frames = len(aligned_positions)
    if not (0 <= _reference_idx < n_frames):
        msg = f"ensemble.merge_graphs: reference index {_reference_idx} out of range for {n_frames} frames"
        raise ValueError(msg)
    if conformer_graphs is not None and len(conformer_graphs) != n_frames:
        msg = (
            "ensemble.merge_graphs: conformer_graphs length does not match "
            f"aligned_positions ({len(conformer_graphs)} != {n_frames})"
        )
        raise ValueError(msg)

    frame_order = [_reference_idx] + [idx for idx in range(n_frames) if idx != _reference_idx]
    primary_graph = conformer_graphs[_reference_idx] if conformer_graphs is not None else reference_graph
    primary_nodes = _node_list(primary_graph)
    primary_real_nodes = [n for n in primary_nodes if primary_graph.nodes[n].get("symbol") != "*"]
    n_real = len(primary_real_nodes)

    if aligned_positions[_reference_idx].shape[0] != n_real:
        msg = (
            "ensemble.merge_graphs: position array length does not match "
            f"real atom count in reference graph (got {aligned_positions[_reference_idx].shape[0]}, expected {n_real})"
        )
        raise ValueError(msg)

    merged = nx.Graph()
    merged.graph.update(copy.deepcopy(primary_graph.graph))
    merged.graph.pop("aromatic_rings", None)  # rebuilt through every frame's node map
    merged_centroids: list[int] = []
    merged_centroid_sites: dict[int, tuple[int, ...]] = {}

    def _prepare_centroids(
        source: nx.Graph,
        centroid_nodes: list,
        node_map: dict,
        real_nodes: list,
        positions: np.ndarray,
    ) -> np.ndarray:
        """Return aligned dummy positions and translate NCI centroid metadata."""
        real_position_index = {node: idx for idx, node in enumerate(real_nodes)}
        source_centroids = set(source.graph.get("nci_centroid", []))
        source_sites = source.graph.get("nci_centroid_sites", {})
        centroid_positions = []
        for old_id in centroid_nodes:
            new_id = node_map[old_id]
            sites = tuple(source_sites.get(old_id, ()))
            if sites and all(site in real_position_index for site in sites):
                site_positions = np.array([positions[real_position_index[site]] for site in sites])
                centroid_position = site_positions.mean(axis=0)
            else:
                centroid_position = np.asarray(source.nodes[old_id]["position"], dtype=float)
            centroid_positions.append(centroid_position)
            if old_id in source_centroids:
                merged_centroids.append(new_id)
                if sites:
                    merged_centroid_sites[new_id] = tuple(node_map[site] for site in sites)
        return np.asarray(centroid_positions, dtype=float).reshape((-1, 3))

    # Primary IDs remain source-bound; source arrays are never reordered.
    next_id = max(primary_nodes) + 1 if primary_nodes else 0
    for display_idx, conf_idx in enumerate(frame_order):
        pos = aligned_positions[conf_idx]
        frame_graph = conformer_graphs[conf_idx] if conformer_graphs is not None else reference_graph
        frame_nodes = _node_list(frame_graph)
        frame_real_nodes = [n for n in frame_nodes if frame_graph.nodes[n].get("symbol") != "*"]
        frame_centroid_nodes = [n for n in frame_nodes if frame_graph.nodes[n].get("symbol") == "*"]
        if pos.shape[0] != len(frame_real_nodes):
            msg = (
                "ensemble.merge_graphs: position array length does not match "
                f"real atom count in conformer {conf_idx} (got {pos.shape[0]}, expected {len(frame_real_nodes)})"
            )
            raise ValueError(msg)

        is_reference = conf_idx == _reference_idx
        color = (
            conformer_colors[conf_idx]
            if not is_reference and conformer_colors is not None and conf_idx < len(conformer_colors)
            else None
        )
        opacity = (
            conformer_opacities[conf_idx]
            if not is_reference and conformer_opacities is not None and conf_idx < len(conformer_opacities)
            else None
        )
        if display_idx == 0:
            id_map = {node: node for node in frame_real_nodes}
            centroid_map = {node: node for node in frame_centroid_nodes}
        else:
            id_map = {old: next_id + i for i, old in enumerate(frame_real_nodes)}
            next_id += len(frame_real_nodes)
            centroid_map = {old: next_id + i for i, old in enumerate(frame_centroid_nodes)}
            next_id += len(frame_centroid_nodes)
        all_map = {**id_map, **centroid_map}
        z_offset = display_idx * _Z_NUDGE if z_nudge else 0.0

        all_positions = np.vstack(
            (
                pos,
                _prepare_centroids(frame_graph, frame_centroid_nodes, all_map, frame_real_nodes, pos),
            )
        )
        stamp_structure_nodes(
            merged,
            frame_graph,
            all_map,
            all_positions,
            molecule_index=display_idx,
            color=color,
            opacity=opacity,
            z_offset=z_offset,
        )
        for node in all_map.values():
            merged.nodes[node]["frame_index"] = conf_idx
        stamp_structure_edges(merged, frame_graph, all_map, molecule_index=display_idx, color=color)
        merge_aromatic_rings(merged, frame_graph, id_map)

    if merged_centroids:
        merged.graph["nci_centroid"] = merged_centroids
        merged.graph["nci_centroid_sites"] = merged_centroid_sites
    else:
        merged.graph.pop("nci_centroid", None)
        merged.graph.pop("nci_centroid_sites", None)

    return merged
