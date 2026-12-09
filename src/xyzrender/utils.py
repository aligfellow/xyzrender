"""Shared input and geometric utilities for xyzrender."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, overload

import numpy as np

if TYPE_CHECKING:
    import networkx as nx

    from xyzrender.cube import CubeData
    from xyzrender.types import CellData


def parse_atom_indices(spec: str | list[int], *, one_indexed: bool = False) -> list[int]:
    """Parse an atom specifier into a list of atom indices.

    Accepts a 1-indexed string (``"1-5,8,12"``) or a 1-indexed
    ``list[int]``.  By default converts to 0-indexed output.
    Pass ``one_indexed=True`` to keep 1-indexed (for passing to API
    functions that expect user-facing numbering).
    """
    offset = 0 if one_indexed else -1
    if isinstance(spec, list):
        return [i + offset for i in spec]
    if not isinstance(spec, str) or not spec.strip():
        return []
    indices: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            indices.extend(range(int(a) + offset, int(b) + offset + 1))
        else:
            indices.append(int(part) + offset)
    return indices


def project_point(point, scale, cx, cy, cw, ch):
    """3D position → 2D pixel coordinates (y-flipped for SVG)."""
    return cw / 2 + scale * (point[0] - cx), ch / 2 - scale * (point[1] - cy)


def ring_side(pos, ai, aj, aromatic_rings, x1, y1, x2, y2, px, py, scale, cx, cy, canvas_w, canvas_h):
    """Which perpendicular side (+1/-1) of the bond faces the aromatic ring center."""
    for ring in aromatic_rings:
        if ai in ring and aj in ring:
            centroid = pos[list(ring)].mean(axis=0)
            rcx, rcy = project_point(centroid, scale, cx, cy, canvas_w, canvas_h)
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            return 1 if px * (rcx - mx) + py * (rcy - my) > 0 else -1
    return 1


@dataclass(frozen=True, eq=False)
class RigidTransform:
    """A known rotation and explicit source/target centers; no pose inference."""

    rotation: np.ndarray
    source_center: np.ndarray
    target_center: np.ndarray

    def __post_init__(self) -> None:
        """Own readonly arrays before a pose is retained or sent to workers."""
        for name in ("rotation", "source_center", "target_center"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    def __deepcopy__(self, memo):
        """Known immutable poses can be shared across owned model copies."""
        return self

    def __reduce__(self):
        """Restore readonly ownership when a worker deserializes a pose."""
        return type(self), (self.rotation, self.source_center, self.target_center)

    @classmethod
    def fit(cls, original: np.ndarray, target: np.ndarray) -> RigidTransform:
        """Register paired source positions once at a source boundary."""
        return cls(kabsch_rotation(original, target), original.mean(axis=0), target.mean(axis=0))

    def then(self, after: RigidTransform) -> RigidTransform:
        """Compose a known subsequent pose without inferring it from atoms."""
        return RigidTransform(after.rotation @ self.rotation, self.source_center, after.points(self.target_center))

    def inverse(self) -> RigidTransform:
        """Map a model-space pivot back into its declared source frame."""
        return RigidTransform(self.rotation.T, self.target_center, self.source_center)

    def points(self, points: np.ndarray, *, copy: bool = True) -> np.ndarray:
        """Transform points; ``copy=False`` consumes an owned floating-point buffer."""
        if copy:
            centered = points - self.source_center
        else:
            centered = points
            centered -= self.source_center
        transformed = centered @ self.rotation.T
        transformed += self.target_center
        return transformed

    def directions(self, directions: np.ndarray) -> np.ndarray:
        """Rotate arrows, normals or lattice vectors without translating."""
        return directions @ self.rotation.T

    def apply_cell(self, cell: CellData) -> None:
        """Transform an owned cell's directions and origin."""
        cell.lattice = self.directions(np.asarray(cell.lattice))
        cell.cell_origin = self.points(np.asarray(cell.cell_origin))

    def apply_lattice(self, graph: nx.Graph, cell: CellData | None = None) -> None:
        """Transform owned cell geometry and synchronize its graph metadata."""
        if cell is not None:
            self.apply_cell(cell)
            graph.graph["lattice"] = cell.lattice
            graph.graph["lattice_origin"] = cell.cell_origin
        elif "lattice" in graph.graph:
            graph.graph["lattice"] = self.directions(np.asarray(graph.graph["lattice"]))
            graph.graph["lattice_origin"] = self.points(np.asarray(graph.graph.get("lattice_origin", np.zeros(3))))

    def apply(
        self,
        graph: nx.Graph,
        cell: CellData | None = None,
        *,
        positions: np.ndarray | None = None,
    ) -> None:
        """Transform owned atom coordinates and their cell through the same pose."""
        self.apply_positions(graph, positions=positions)
        self.apply_lattice(graph, cell)

    def apply_positions(self, graph: nx.Graph, *, positions: np.ndarray | None = None) -> None:
        """Transform owned atom positions without introducing cell metadata."""
        nodes = list(graph.nodes())
        if positions is None:
            positions = np.array([graph.nodes[n]["position"] for n in nodes])
        for node, position in zip(nodes, self.points(positions), strict=True):
            graph.nodes[node]["position"] = tuple(position.tolist())


def axis_angle_matrix(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rodrigues rotation about a nonzero axis, with an angle in degrees."""
    theta = np.radians(angle_deg)
    k = axis / np.linalg.norm(axis)
    c, s = np.cos(theta), np.sin(theta)
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return c * np.eye(3) + s * cross + (1 - c) * np.outer(k, k)


def transform_points(
    points: np.ndarray,
    rotation: np.ndarray | None,
    source_center: np.ndarray | None = None,
    target_center: np.ndarray | None = None,
) -> np.ndarray:
    """Apply the optional pose accepted by the existing surface builders.

    The input is an owned grid-point buffer and may be consumed.
    A missing rotation preserves the original points, including when centers
    are provided. This adapter retains the builders' existing public behavior.
    """
    if rotation is None:
        return points
    source = np.zeros(3) if source_center is None else source_center
    target = np.zeros(3) if target_center is None else target_center
    return RigidTransform(rotation, source, target).points(points, copy=False)


@overload
def pca_orient(
    pos: np.ndarray,
    priority_pairs: list[tuple[int, int]] | None = ...,
    priority_weight: float = ...,
    *,
    fit_mask: np.ndarray | None = ...,
    return_matrix: Literal[False] = ...,
) -> np.ndarray: ...


@overload
def pca_orient(
    pos: np.ndarray,
    priority_pairs: list[tuple[int, int]] | None = ...,
    priority_weight: float = ...,
    *,
    fit_mask: np.ndarray | None = ...,
    return_matrix: Literal[True] = ...,
) -> tuple[np.ndarray, np.ndarray]: ...


def pca_orient(
    pos: np.ndarray,
    priority_pairs: list[tuple[int, int]] | None = None,
    priority_weight: float = 5.0,
    *,
    fit_mask: np.ndarray | None = None,
    return_matrix: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Align molecule: largest variance along x, then y, smallest along z (depth).

    If *priority_pairs* are given (e.g. TS bonds), those atom positions are
    up-weighted so their bond vectors preferentially lie in the xy (visible) plane.
    If *fit_mask* is given, only those positions are used to compute the PCA
    axes; the rotation is still applied to all positions.  This prevents NCI
    centroid dummy nodes from influencing the orientation.
    """
    pose = pca_transform(pos, priority_pairs, priority_weight, fit_mask=fit_mask)
    oriented = pose.points(pos)
    return (oriented, pose.rotation.copy()) if return_matrix else oriented


def pca_transform(
    pos: np.ndarray,
    priority_pairs: list[tuple[int, int]] | None = None,
    priority_weight: float = 5.0,
    *,
    fit_mask: np.ndarray | None = None,
) -> RigidTransform:
    """Fit the PCA pose; priority pairs address full input rows, even with a fit mask."""
    fit = pos[fit_mask] if fit_mask is not None else pos
    centroid = fit.mean(axis=0)
    c_fit = fit - centroid
    # Degenerate fits retain the existing convention and ignore priority pairs.
    if len(c_fit) < 3 or np.allclose(c_fit, 0, atol=1e-12):
        return RigidTransform(_pca_axes(c_fit), centroid, np.zeros(3))
    if priority_pairs:
        extra = np.array([pos[i] - centroid for pair in priority_pairs for i in pair]) * priority_weight
        c_weighted = np.vstack([c_fit, extra])
    else:
        c_weighted = c_fit
    rot = _pca_axes(c_weighted)
    # TS priority bonds lie horizontally in the visible plane.
    if priority_pairs:
        oriented = (pos - centroid) @ rot.T
        vecs = np.array([oriented[j, :2] - oriented[i, :2] for i, j in priority_pairs])
        avg_dir = vecs.mean(axis=0)
        if np.linalg.norm(avg_dir) > 1e-6:
            theta = -np.arctan2(avg_dir[1], avg_dir[0])
            ct, st = np.cos(theta), np.sin(theta)
            rot = np.array([[ct, -st, 0], [st, ct, 0], [0, 0, 1]]) @ rot
    return RigidTransform(rot, centroid, np.zeros(3))


def pca_matrix(pos: np.ndarray) -> np.ndarray:
    """Compute PCA rotation matrix (Vt) without applying it."""
    return _pca_axes(pos - pos.mean(axis=0))


def _pca_axes(c: np.ndarray) -> np.ndarray:
    """Proper PCA axes from centered fit positions, including degenerate cases."""
    if len(c) < 2 or np.allclose(c, 0, atol=1e-12):
        return np.eye(3)
    if len(c) == 2:
        ax = c[1] - c[0]
        ax /= np.linalg.norm(ax)
        ref = np.eye(3)[np.argmin(np.abs(ax))]
        z = np.cross(ax, ref)
        z /= np.linalg.norm(z)
        y = np.cross(z, ax)
        return np.vstack([ax, y, z])
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    if np.linalg.det(vt) < 0:
        vt[-1] *= -1
    return vt


def align_cube_to_atoms(
    cube: CubeData | None,
    graph: nx.Graph,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Kabsch rotation from cube atom positions to current graph positions.

    Replaces the cube-alignment half of the old ``resolve_orientation``
    function.  Pure read: no mutation of either *cube* or *graph*.

    Returns ``(rot, atom_centroid, target_centroid)`` where:

    - ``rot`` is the 3x3 rotation that maps cube-frame to graph-frame, or
      ``None`` when no rotation is needed (positions already match within
      ``1e-6``, or *cube* is ``None``).
    - ``atom_centroid`` is the centroid of *cube*'s atom positions (or the
      graph centroid if *cube* is ``None``) — used by surface builders to
      translate cube-grid points before rotating.
    - ``target_centroid`` is the centroid of the current graph positions —
      used by surface builders as the translation after rotating.
    """
    node_ids = list(graph.nodes())
    curr = np.array([graph.nodes[i]["position"] for i in node_ids], dtype=float)
    target_centroid = curr.mean(axis=0)

    if cube is None:
        return None, target_centroid, target_centroid

    orig = np.array([p for _, p in cube.atoms], dtype=float)
    atom_centroid = orig.mean(axis=0)
    if np.allclose(orig, curr, atol=1e-6):
        return None, atom_centroid, target_centroid
    rot = kabsch_rotation(orig, curr)
    return rot, atom_centroid, target_centroid


def rotation_to_align(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Return the rotation matrix mapping unit vector *v_from* onto *v_to*.

    Uses Rodrigues' formula on the cross-product axis.  Handles the parallel
    and anti-parallel edge cases (180° flip picks an arbitrary perpendicular).
    """
    a = v_from / np.linalg.norm(v_from)
    b = v_to / np.linalg.norm(v_to)
    cos = float(np.dot(a, b))
    if cos > 0.9999:
        return np.eye(3)
    if cos < -0.9999:
        perp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, perp)
    else:
        axis = np.cross(a, b)
    axis /= np.linalg.norm(axis)
    angle = np.arccos(np.clip(cos, -1.0, 1.0))
    k = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def apply_axis_angle_rotation(
    graph: nx.Graph, axis: np.ndarray, angle: float, *, center: np.ndarray | None = None
) -> None:
    """Rotate all atom positions in-place around an arbitrary axis (degrees).

    Uses Rodrigues' rotation formula for a clean rotation around a single
    axis vector. Rotation is around *center*, or the molecular centroid
    when omitted.

    Parameters
    ----------
    graph:
        Molecular graph whose node positions are updated in-place.
    axis:
        3-vector defining the rotation axis (need not be normalised).
    angle:
        Rotation angle in degrees.
    """
    nodes = list(graph.nodes())
    positions = np.array([graph.nodes[n]["position"] for n in nodes])
    centroid = positions.mean(axis=0) if center is None else np.asarray(center, dtype=float)
    RigidTransform(axis_angle_matrix(axis, angle), centroid, centroid).apply(graph, positions=positions)


def kabsch_rotation(original: np.ndarray, target: np.ndarray, *, center: bool = True) -> np.ndarray:
    """Compute optimal rotation matrix from *original* to *target* positions.

    Both arrays must have shape ``(N, 3)``.  When *center* is ``True``
    (default), both point sets are centered internally (centroids subtracted)
    before computing the rotation via SVD.  Pass ``center=False`` when points
    are already expressed relative to a fixed pivot origin.
    Handles reflections by correcting the sign of the determinant.

    Returns the 3x3 rotation matrix R such that ``(original - c) @ R.T``
    best aligns with ``(target - c)`` (with ``c = 0`` when ``center=False``).
    """
    oc = original - original.mean(axis=0) if center else original
    tc = target - target.mean(axis=0) if center else target
    h = oc.T @ tc
    u, _, vt = np.linalg.svd(h)
    d = np.linalg.det(vt.T @ u.T)
    return vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ u.T


def kabsch_align(
    ref_positions: np.ndarray,
    mobile_positions: np.ndarray,
    align_atoms: list[int] | None = None,
) -> np.ndarray:
    """Kabsch RMSD alignment of *mobile_positions* onto *ref_positions*.

    Parameters
    ----------
    ref_positions, mobile_positions:
        (N, 3) arrays of matching atom positions.  Must have the same shape.
    align_atoms:
        Optional list of 0-indexed atom indices to fit on.  When given (min 3),
        the rotation and translation are computed from this subset only, then
        applied to *all* atoms.  ``None`` (default) fits on every atom.

    Returns
    -------
    np.ndarray, shape (N, 3)
        Aligned positions for *mobile_positions*.
    """
    if ref_positions.shape != mobile_positions.shape:
        msg = f"kabsch_align: shape mismatch — ref {ref_positions.shape} vs mobile {mobile_positions.shape}"
        raise ValueError(msg)

    if align_atoms is not None:
        if len(align_atoms) < 3:
            msg = "kabsch_align: align_atoms must contain at least 3 indices to define a plane"
            raise ValueError(msg)
        n = ref_positions.shape[0]
        for idx in align_atoms:
            if not (0 <= idx < n):
                msg = f"kabsch_align: align_atoms index {idx} out of range for {n} atoms"
                raise ValueError(msg)
        ref_sub = ref_positions[align_atoms]
        mob_sub = mobile_positions[align_atoms]
    else:
        ref_sub = ref_positions
        mob_sub = mobile_positions

    c_ref = ref_sub.mean(axis=0)
    c_mob = mob_sub.mean(axis=0)
    # kabsch_rotation(mobile, ref) → h = mobile_centered.T @ ref_centered → R s.t. mobile @ R.T ≈ ref
    rot = kabsch_rotation(mob_sub, ref_sub)
    return RigidTransform(rot, c_mob, c_ref).points(mobile_positions)


def mcs_kabsch_align(
    ref_positions: np.ndarray,
    mobile_positions: np.ndarray,
    ref_indices: list[int],
    mobile_indices: list[int],
) -> np.ndarray:
    """Kabsch alignment using a matched subset (MCS) of atoms.

    Unlike :func:`kabsch_align`, the two position arrays may have different
    shapes.  The rotation is fitted on the paired subset and applied to all
    of *mobile_positions*.

    Parameters
    ----------
    ref_positions:
        (N1, 3) reference positions.
    mobile_positions:
        (N2, 3) mobile positions.
    ref_indices, mobile_indices:
        Paired indices into the respective position arrays (same length, >= 3).

    Returns
    -------
    np.ndarray, shape (N2, 3)
    """
    ref_sub = ref_positions[ref_indices]
    mob_sub = mobile_positions[mobile_indices]
    c_ref = ref_sub.mean(axis=0)
    c_mob = mob_sub.mean(axis=0)
    rot = kabsch_rotation(mob_sub, ref_sub)
    return RigidTransform(rot, c_mob, c_ref).points(mobile_positions)
