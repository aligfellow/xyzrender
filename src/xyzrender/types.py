"""Core types for xyzrender."""

from __future__ import annotations

import base64
import copy
import logging
import re
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np

from xyzrender.utils import RigidTransform, axis_angle_matrix, pca_transform

if TYPE_CHECKING:
    import os

    import networkx as nx

    from xyzrender.annotations import Annotation
    from xyzrender.colors import Color
    from xyzrender.contours import Lobe3D, SurfaceContours
    from xyzrender.cube import CubeData
    from xyzrender.cube_surfaces import ESPSurface, NCIContours
    from xyzrender.mol_surface import CavityVolume3D, MolecularSurface
    from xyzrender.parsers import MolData
    from xyzrender.protein_io import ProteinData
    from xyzrender.raycast import MOLobeBatch, _ActiveIsosurfaceCells


class BondStyle(Enum):
    """Visual bond style."""

    SOLID = "solid"
    DASHED = "dashed"  # TS bonds
    DOTTED = "dot"  # NCI bonds


@dataclass
class VectorArrow:
    """A 3D vector to be drawn as an arrow in the rendered image.

    Parameters
    ----------
    vector:
        3-component array giving the direction and magnitude of the arrow (Å or
        any consistent unit — the length on screen scales with the molecule).
    origin:
        3D origin point of the arrow tail in the same coordinate frame as atom
        positions.  Set this after resolving ``"com"`` or atom-index origins.
    color:
        CSS hex color string (default ``'#444444'``).
    label:
        Optional text placed near the arrowhead.
    scale:
        Additional per-arrow length scale factor applied on top of any global
        ``vector_scale`` setting (default 1.0).
    host_atom:
        0-based index of the atom this arrow is centred on, or ``None`` when
        the origin was specified as ``"com"`` or explicit coordinates.  Used
        by the renderer to determine whether the arrowhead protrudes in front
        of the host atom without an expensive nearest-neighbour search.
    """

    vector: np.ndarray  # shape (3,)
    origin: np.ndarray  # shape (3,) — resolved Cartesian position
    color: str = "#444444"
    label: str = ""
    scale: float = 1.0
    anchor: str = "tail"  # "tail" (origin = arrow tail) or "center" (origin = arrow midpoint)
    host_atom: int | None = None  # 0-based atom index, or None for com/explicit origins
    draw_on_top: bool = False
    is_axis: bool = False  # True for crystallographic axis arrows (not affected by vector_scale)
    font_size: float | None = None
    width: float | None = None


@dataclass
class CellData:
    """Periodic lattice data for crystal structure rendering.

    Parameters
    ----------
    lattice:
        3x3 array where each row is a lattice vector (a, b, c) in Ångströms.
    cell_origin:
        3-vector (Å) of the (0,0,0) cell corner in the current coordinate frame.
        Defaults to the origin; updated during GIF rotation so the box keeps
        pace with the atoms.
    """

    lattice: np.ndarray  # shape (3, 3), rows = a, b, c in Å
    cell_origin: np.ndarray = field(default_factory=lambda: np.zeros(3))  # (3,) in Å


@dataclass(frozen=True, eq=False)
class SourceInput:
    """Canonical Angstrom builder input and resolved intent, retained read-only.

    File bonds, charges, colors and camera stay on the existing MolData.
    Physical preparation replaces this input when geometry changes. Its atoms
    and cell stay in the same source frame; consumers must not mutate them.
    """

    data: MolData
    charge: int | None = 0
    multiplicity: int | None = None
    kekule: bool = False
    rebuild: bool = False
    quick: bool = False
    cell_data: CellData | None = None
    nci_types: frozenset[str] | None = frozenset()

    def __deepcopy__(self, memo):
        """Share parsed input while graph and cell preparation stay owned."""
        return self

    def to_frame(self) -> dict:
        """Project animation coordinates while retaining their canonical source."""
        return {
            "symbols": [symbol for symbol, _ in self.data.atoms],
            "positions": [position for _, position in self.data.atoms],
            "_source": self,
        }

    @property
    def chemistry(self) -> tuple:
        """Describe inputs that must agree before a graph can be shared.

        Coordinates and cells may vary within one topology policy. Atom order,
        electronic state and effective file chemistry may not.
        """
        file_bonds = None if self.rebuild else self.data.bonds
        return (
            tuple(symbol for symbol, _ in self.data.atoms),
            self.charge,
            self.multiplicity,
            self.kekule,
            self.quick,
            file_bonds,
            self.data.formal_charges if file_bonds is not None else None,
        )


@dataclass(frozen=True)
class SourceFrame:
    """Physical source atoms, node correspondence and known model pose.

    Loaded geometry and correspondence are trusted. Supported API operations
    compose the known pose or remap rows; replacing geometry requires a new
    source binding. Controlled non-rigid preparation rebases the physical
    source while independently invalidating the original volume.
    """

    atoms: tuple[tuple[str, tuple[float, float, float]], ...]
    nodes: tuple[tuple[int, int], ...]
    pose: RigidTransform
    volume_compatible: bool = True

    @classmethod
    def from_graph(
        cls,
        graph: nx.Graph,
        *,
        atoms: list[tuple[str, tuple[float, float, float]]] | None = None,
        volume_compatible: bool = True,
    ) -> SourceFrame:
        """Bind owned physical source geometry before controlled preparation."""
        real = [(node, data) for node, data in graph.nodes(data=True) if data.get("symbol") != "*"]
        return cls(
            tuple(atoms) if atoms is not None else tuple((data["symbol"], tuple(data["position"])) for _, data in real),
            tuple((node, row) for row, (node, _) in enumerate(real)),
            RigidTransform(np.eye(3), np.zeros(3), np.zeros(3)),
            volume_compatible,
        )

    def moved(self, after: RigidTransform) -> SourceFrame:
        """Compose API-owned motion with the known source pose."""
        return replace(self, pose=self.pose.then(after))

    def remapped(self, node_map: dict[int, int]) -> SourceFrame:
        """Retain full source geometry and remap surviving nodes after filtering."""
        return replace(self, nodes=tuple((node_map[node], row) for node, row in self.nodes if node in node_map))

    def volume_pose(self, cube: CubeData) -> RigidTransform:
        """Register an attached volume to the source, then compose with the known pose.

        Supports exact ordered cubes, reordered cubes, and partial-fragment cubes
        (in-place, recentered, or rigidly rotated), emitting a warning whenever a
        partial or reordered alignment is used.
        """
        if not self.volume_compatible:
            raise ValueError("Source-volume pose was invalidated by non-rigid physical preparation")
        return _resolve_cube_pose(cube, self.atoms, self.pose)


def _resolve_cube_pose(
    cube: CubeData,
    source_atoms: tuple[tuple[str, tuple[float, float, float]], ...] | list[tuple[str, tuple[float, float, float]]],
    base_pose: RigidTransform,
    *,
    allow_single_dummy: bool = False,
) -> RigidTransform:
    """Register *cube* onto *source_atoms*, log partial/reordered warnings, and apply *base_pose*."""
    from xyzrender.align import register_cube_to_source

    if len(cube.atoms) == 0:
        source = np.array([position for _, position in source_atoms], dtype=float)
        centroid = source.mean(axis=0) if len(source) > 0 else np.zeros(3, dtype=float)
        return RigidTransform(base_pose.rotation, centroid, base_pose.points(centroid))

    reg = register_cube_to_source(cube.atoms, source_atoms, allow_single_dummy=allow_single_dummy)
    if reg.is_partial:
        sym_note = (
            f"; {reg.n_symmetric} symmetry-equivalent placements found"
            " — check orientation if cube field breaks symmetry"
            if reg.n_symmetric > 1
            else ""
        )
        if reg.mode == "source_frame":
            logger.warning(
                "Partial cube (1 unmatched placeholder atom vs %d source atoms) — assuming source coordinate frame",
                len(source_atoms),
            )
        elif len(cube.atoms) != len(source_atoms):
            mode_label = {
                "in_place": "matched in source frame",
                "translated": "translated to source frame",
                "rotated": "rotated/translated to source frame",
            }.get(reg.mode, reg.mode)
            unit = "heavy atoms" if reg.heavy_only else "atoms"
            logger.warning(
                "Partial cube (%d/%d atoms; %d/%d %s matched, %s, RMSD %.3f Å%s) — aligned onto full geometry",
                len(cube.atoms),
                len(source_atoms),
                reg.n_matched,
                reg.n_cube,
                unit,
                mode_label,
                reg.rmsd,
                sym_note,
            )
        else:
            logger.warning(
                "Cube atom order differs from structure (%d/%d matched, %s, RMSD %.3f Å%s)"
                " — aligned onto full geometry",
                reg.n_matched,
                reg.n_cube,
                reg.mode,
                reg.rmsd,
                sym_note,
            )

    pose = reg.transform.then(base_pose)
    centroid = np.array([position for _, position in cube.atoms], dtype=float).mean(axis=0)
    return RigidTransform(pose.rotation, centroid, pose.points(centroid))


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VibrationFrames:
    """Admitted generated frames and their frequency/reference correspondence.

    Canonical sources stay read-only while the model carries the known view.
    ``frame_request`` retains the requested sample count, which XYZ inputs may
    ignore, so reuse never mistakes a differently requested generation.
    """

    mode: int
    reference_idx: int
    sources: tuple[SourceInput, ...]
    frequencies: tuple[float, ...] | None
    frame_request: int | None


@dataclass
class EnsembleFrames:
    """Per-conformer data for an ensemble loaded with ``load(ensemble=True)``.

    Kept separate from ``Molecule.graph`` (which holds only the reference frame)
    so the graph always represents a single n_atoms structure regardless of
    ensemble size.  Consumers (render, render_gif) build the merged multi-
    conformer graph lazily from these arrays.

    Attributes
    ----------
    positions:
        Stacked conformer positions, shape ``(n_conformers, n_atoms, 3)``.
        Frames use model coordinates after the requested alignment/view.
        Canonical source records retain the collection preparation inputs.
        Contiguous memory allows vectorised rotation across all conformers
        simultaneously (single matmul for GIF frames).
    colors:
        Resolved hex color string per conformer (``None`` = use CPK).
    opacities:
        Per-conformer opacity override (``None`` = fully opaque).
    conformer_graphs:
        Optional per-frame graphs for rebuilt topology or independently
        detected NCI interactions.  ``None`` means all frames share the
        reference topology.
    reference_idx:
        Index into *positions* / *colors* / *opacities* that is the reference.
        Display realization makes this frame primary without reordering sources.
    """

    positions: np.ndarray  # shape (n_conformers, n_atoms, 3)
    colors: list[str | None]  # per-conformer hex color
    opacities: list[float | None]  # per-conformer opacity
    conformer_graphs: list[nx.Graph] | None = None
    reference_idx: int = 0
    _sources: tuple[SourceInput, ...] = field(default=(), init=False, repr=False, compare=False)
    _auto_align: bool = field(default=True, init=False, repr=False, compare=False)
    _align_atoms: tuple[int, ...] | None = field(default=None, init=False, repr=False, compare=False)
    _nci_types: frozenset[str] | None = field(default=frozenset(), init=False, repr=False, compare=False)


@dataclass(frozen=True)
class ProteinSourcePolicy:
    """Chemistry and connectivity policy shared across protein load, ligands, and measurements."""

    charge: int = 0
    multiplicity: int | None = None
    kekule: bool = False
    rebuild: bool = False
    quick: bool = True


@dataclass
class Molecule:
    """Container for a loaded molecular structure.

    Obtain via :func:`load`.  Pass directly to :func:`render` or
    :func:`render_gif` to avoid re-parsing the file.

    For ensemble molecules (``load(ensemble=True)``), ``graph`` holds only the
    reference conformer (n_atoms nodes).  The full per-conformer data lives in
    ``ensemble``; the merged multi-conformer graph is built lazily at render time.

    Loaded source geometry is maintained by API operations. Declare externally
    edited raw geometry with a new ``Molecule(graph=...)`` before using it.
    """

    graph: nx.Graph
    cube_data: CubeData | None = None
    cell_data: CellData | None = None
    oriented: bool = False
    ensemble: EnsembleFrames | None = None
    protein: ProteinData | None = None
    _source_frame: SourceFrame | None = field(default=None, init=False, repr=False, compare=False)
    _input: SourceInput | None = field(default=None, init=False, repr=False, compare=False)
    _trajectory_sources: tuple[SourceInput, ...] = field(default=(), init=False, repr=False, compare=False)
    _trajectory_reference_idx: int = field(default=0, init=False, repr=False, compare=False)
    _vibration: VibrationFrames | None = field(default=None, init=False, repr=False, compare=False)
    protein_pose: RigidTransform | None = field(default=None, init=False, repr=False, compare=False)
    protein_nci_types: frozenset[str] | None = field(default=frozenset(), init=False, repr=False, compare=False)
    protein_policy: ProteinSourcePolicy = field(
        default_factory=ProteinSourcePolicy, init=False, repr=False, compare=False
    )

    @property
    def lattice(self) -> np.ndarray | None:
        """Crystal lattice as a 3x3 numpy array, or ``None`` if non-periodic."""
        return self.cell_data.lattice if self.cell_data is not None else None

    def copy(self) -> "Molecule":
        """Deep-copy the parts that ``render()`` must not mutate.

        Graph and cell_data are deep-copied; cube_data and ensemble frames are
        read-only after parsing and are shared, as are admitted vibration
        frames and the parsed source input.
        Encapsulates the contract from
        MEMORY.md (render must never mutate caller's mol).
        """
        result = copy.copy(self)
        result.graph = copy.deepcopy(self.graph)
        result.cell_data = copy.deepcopy(self.cell_data)
        return result

    def _source(self) -> SourceFrame:
        """Retain source identity before controlled geometry preparation."""
        if self._source_frame is None:
            self._source_frame = SourceFrame.from_graph(self.graph)
        return self._source_frame

    def _apply_pose(self, pose: RigidTransform, *, positions: np.ndarray | None = None) -> None:
        """API-owned geometry application keeps source provenance with the model."""
        source = self._source()
        if self.ensemble is not None:
            ensemble = self.ensemble
            moved = copy.copy(ensemble)
            moved.positions = pose.points(ensemble.positions)
            if ensemble.conformer_graphs is not None:
                moved.conformer_graphs = []
                for idx, graph in enumerate(ensemble.conformer_graphs):
                    if idx == ensemble.reference_idx:
                        moved.conformer_graphs.append(self.graph)
                    else:
                        owned_graph = copy.deepcopy(graph)
                        pose.apply(owned_graph)
                        moved.conformer_graphs.append(owned_graph)
            self.ensemble = moved
        pose.apply(self.graph, self.cell_data, positions=positions)
        if self.protein is not None:
            self.protein_pose = self.protein_pose.then(pose) if self.protein_pose is not None else pose
        self._source_frame = source.moved(pose)

    def _surface_pose(self, cube: CubeData) -> RigidTransform:
        """Register an attached volume against the trusted physical source."""
        if self.protein is not None:
            base_pose = self.protein_pose or RigidTransform(
                np.eye(3, dtype=float), np.zeros(3, dtype=float), np.zeros(3, dtype=float)
            )
            source_atoms, _ = self.protein.all_atoms_and_bonds(pose=None)
            return _resolve_cube_pose(cube, source_atoms, base_pose, allow_single_dummy=True)
        return self._source().volume_pose(cube)

    def orient(
        self,
        *,
        tilt_degrees: float | None = None,
        priority_pairs: list[tuple[int, int]] | None = None,
        force: bool = False,
        return_transform: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """PCA-orient atoms, lattice, and ``graph['lattice']`` atomically.

        Idempotent: no-op when ``self.oriented`` is True unless ``force=True``.
        Atoms are written back centred at the origin (mean = 0).  Ghost nodes
        (``symbol == "*"``, NCI dummies) are excluded from the PCA fit so they
        don't bias the orientation.  Lattice direction vectors and the cell
        origin are rotated together and synced across ``cell_data`` and
        ``graph['lattice']`` / ``graph['lattice_origin']``.
        Priority pairs identify graph nodes, independently of insertion order.

        When *return_transform* is True, returns ``(rot, fit_centroid)`` so a
        caller (e.g. overlay setup) can mirror the same rigid transform onto
        a second molecule.
        """
        if self.oriented and not force:
            return None

        if self.protein is not None:
            pose = self.protein.pca_pose(
                self.graph,
                self.protein_pose,
                use_focus=bool(self.protein.focus_ligand_nodes),
                tilt_degrees=tilt_degrees,
            )
            if pose is not None:
                self._apply_pose(pose)
                self.oriented = True
                return (pose.rotation.copy(), pose.source_center.copy()) if return_transform else None
            self.oriented = True
            return None

        node_ids = list(self.graph.nodes())
        if not node_ids:
            self.oriented = True
            return None

        pos = np.array([self.graph.nodes[i]["position"] for i in node_ids], dtype=float)
        _, fit_mask = self._fit_centroid(node_ids, pos)
        rows = {node: row for row, node in enumerate(node_ids)}
        pairs = [(rows[first], rows[second]) for first, second in priority_pairs] if priority_pairs else None
        pose = pca_transform(pos, priority_pairs=pairs, fit_mask=fit_mask)
        if tilt_degrees is not None:
            rx = axis_angle_matrix(np.array([1.0, 0.0, 0.0]), tilt_degrees)
            pose = RigidTransform(rx @ pose.rotation, pose.source_center, pose.target_center)
        self._apply_pose(pose, positions=pos)
        self.oriented = True
        return (pose.rotation.copy(), pose.source_center.copy()) if return_transform else None

    def _fit_centroid(self, node_ids: list, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Centroid of the real atoms, plus the mask that selects them.

        Ghost nodes (``symbol == "*"``, NCI dummies) are excluded so they can't
        bias an orientation fit.  The mask is ``None`` when every node is real.
        """
        atom_mask = np.array([self.graph.nodes[i].get("symbol") != "*" for i in node_ids])
        fit_mask = atom_mask if not atom_mask.all() else None
        return (pos[fit_mask] if fit_mask is not None else pos).mean(axis=0), fit_mask

    def _apply_camera(self, rotation: np.ndarray, *, source_center: np.ndarray | None = None) -> None:
        """Rotate into a camera frame read from the file and mark oriented.

        Used for the CJSON ``properties.modelView`` matrix. The selected pivot
        maps to the origin. By default it is the real-atom centroid, as in
        :meth:`orient`; an explicit source center preserves the saved-view
        pivot when physical preparation moves atoms.
        """
        node_ids = list(self.graph.nodes())
        if not node_ids:
            self.oriented = True
            return

        pos = np.array([self.graph.nodes[i]["position"] for i in node_ids], dtype=float)
        centroid = source_center
        if centroid is None:
            centroid, _ = self._fit_centroid(node_ids, pos)
        self._apply_pose(RigidTransform(rotation, centroid, np.zeros(3)), positions=pos)
        self.oriented = True
        logger.info("Applied saved camera orientation from file")

    def to_xyz(self, path: str | os.PathLike, title: str = "") -> None:
        """Write the molecule to an XYZ file.

        If the molecule carries ``cell_data`` (e.g. loaded with ``cell=True``
        or ``crystal=...``), the file is written in extXYZ format with a
        ``Lattice=`` header so it can be reloaded with ``load(..., cell=True)``.
        Ghost (periodic image) atoms are excluded.

        Parameters
        ----------
        path:
            Output path — should end with ``.xyz``.
        title:
            Comment line written as the second line of the file.
        """
        if not path or not str(path).strip():
            msg = "to_xyz: output path cannot be empty"
            raise ValueError(msg)
        if not str(path).lower().endswith(".xyz"):
            logger.warning("to_xyz: output path does not end with .xyz: %s", path)
        if len(self.graph) == 0 and self.protein is not None:
            atoms_out, _ = self.protein.all_atoms_and_bonds(self.protein_pose)
        else:
            atoms_out = [
                (self.graph.nodes[i]["symbol"], self.graph.nodes[i]["position"])
                for i in self.graph.nodes()
                if self.graph.nodes[i].get("symbol", "") != "*"
            ]

        lines: list[str] = [f"{len(atoms_out)}\n"]

        if self.cell_data is not None:
            lat = self.cell_data.lattice  # shape (3, 3), rows = a, b, c in Å
            flat = " ".join(f"{v:.10g}" for v in lat.ravel())
            header = f'Lattice="{flat}" Properties=species:S:1:pos:R:3'
            if title:
                header = f"{header} # {title}"
            lines.append(header + "\n")
        else:
            lines.append((title or "") + "\n")

        for sym, (x, y, z) in atoms_out:
            lines.append(f"{sym:<3} {x:15.8f} {y:15.8f} {z:15.8f}\n")

        Path(path).write_text("".join(lines))


@dataclass
class SceneState:
    """Computed, scene-specific geometry, surfaces, and macromolecular poses.

    Separated from reusable :class:`RenderConfig` style preferences so configs
    stay lightweight, JSON-aligned, and never carry per-render computed state.
    """

    # Computed surfaces
    mo_contours: SurfaceContours | None = None
    dens_contours: SurfaceContours | None = None
    esp_surface: ESPSurface | None = None
    nci_contours: NCIContours | None = None
    mol_surfaces: list[MolecularSurface] = field(default_factory=list)
    # Crystal & hull/pore runtime geometry
    cell_data: CellData | None = None
    pore_node_ids: list[list[int]] | None = None
    pore_centroids: list[tuple[float, float, float]] | None = None
    pore_radii: list[float] | None = None
    hull_vertex_sets: list[list[tuple[float, float, float]]] | None = None
    # Protein macromolecular structures & poses
    protein_data: ProteinData | None = None
    protein_pose: RigidTransform | None = None
    overlay_proteins: list[tuple[ProteinData, RigidTransform | None, OverlayConfig]] = field(default_factory=list)


@dataclass(frozen=True)
class PreparedScene:
    """Owned molecular geometry, style config, legend, and runtime scene state."""

    model: Molecule
    config: RenderConfig
    legend: ScalarLegend | None
    state: SceneState = field(default_factory=SceneState)


@dataclass(frozen=True)
class ViewPolicy:
    """Explicit fit semantics retained by the existing public adapters."""

    real_atoms: bool = True
    ts_priority: bool = False
    min_nodes: int = 1


AtomList: TypeAlias = list[tuple[str, tuple[float, float, float]]]
AtomSelector: TypeAlias = str | list[int]

ATOM_APPEARANCE = "_xyzrender_atom_appearance"
BOND_APPEARANCE = "_xyzrender_bond_appearance"
STYLE_SOURCE = "_xyzrender_style_source"


class _SharedAppearance:
    def __deepcopy__(self, memo):
        """Share immutable appearance and its render-owned, read-only style."""
        return self


@dataclass(frozen=True)
class ElementStyle(_SharedAppearance):
    """Lightweight immutable atom/bond drawing style shared across appearance records.

    Decouples graph node and edge appearance from the full :class:`RenderConfig` so
    copying or pickling a :class:`DrawingScene` never carries scene-level assets
    through graph attributes.
    """

    gradient: bool | Literal["smooth", "bands"]
    gradient_bands: int
    atom_gradient_strength: float
    bond_gradient: bool
    bond_gradient_strength: float
    hue_shift_factor: float
    light_shift_factor: float
    saturation_shift_factor: float
    atom_wash: float
    atoms_above_bonds: bool
    skeletal_style: bool
    skeletal_label_color: str | None
    bond_gap: float
    bond_color: str
    ts_dash: tuple[float, float]
    ts_width: float
    nci_dash: tuple[float, float]
    nci_width: float

    @classmethod
    def from_config(cls, cfg: RenderConfig) -> ElementStyle:
        """Extract immutable element drawing fields from *cfg*."""
        return cls(
            gradient=cfg.gradient,
            gradient_bands=cfg.gradient_bands,
            atom_gradient_strength=cfg.atom_gradient_strength,
            bond_gradient=cfg.bond_gradient,
            bond_gradient_strength=cfg.bond_gradient_strength,
            hue_shift_factor=cfg.hue_shift_factor,
            light_shift_factor=cfg.light_shift_factor,
            saturation_shift_factor=cfg.saturation_shift_factor,
            atom_wash=cfg.atom_wash,
            atoms_above_bonds=cfg.atoms_above_bonds,
            skeletal_style=cfg.skeletal_style,
            skeletal_label_color=cfg.skeletal_label_color,
            bond_gap=cfg.bond_gap,
            bond_color=cfg.bond_color,
            ts_dash=cfg.ts_dash,
            ts_width=cfg.ts_width,
            nci_dash=cfg.nci_dash,
            nci_width=cfg.nci_width,
        )


@dataclass(frozen=True, eq=False)
class AtomAppearance(_SharedAppearance):
    """Concrete atom presentation; lengths remain unprojected."""

    style: ElementStyle
    color: Color
    endpoint_hex: str
    atom_scale: float
    raw_vdw: float
    radius: float
    vdw_radius: float
    vdw_stroke_width: float
    stroke_width: float
    stroke_color: str
    opacity: float
    hidden: bool
    glow: bool
    vdw: bool


@dataclass(frozen=True, eq=False)
class BondAppearance(_SharedAppearance):
    """Final drawing order and style, separate from physical bond metadata.

    ``display_only`` identifies an absent edge created by a manual TS/NCI/cmap
    pair. Existing scientific, global-rule and haptic edges remain structural.
    """

    order: float
    style: BondStyle
    config: ElementStyle
    color: str | None
    width: float
    outline_width: float
    outline_color: str
    opacity: float
    display_only: bool


@dataclass(frozen=True, eq=False)
class ScalarLegend(_SharedAppearance):
    """One resolved scalar range and palette for the scene."""

    vmin: float
    vmax: float
    palette: str


# ---------------------------------------------------------------------------
# Surface parameter defaults — named constants
# ---------------------------------------------------------------------------

DEFAULT_SURFACE_OPACITY: float = 0.7
DEFAULT_MO_ISOVALUE: float = 0.05
DEFAULT_MO_POS_COLOR: str = "steelblue"
DEFAULT_MO_NEG_COLOR: str = "maroon"

DEFAULT_DENS_ISOVALUE: float = 0.001
DEFAULT_DENS_COLOR: str = "steelblue"

DEFAULT_ESP_ISOVALUE: float = 0.001

DEFAULT_SURF_COLOR: str = "steelblue"
DEFAULT_PROTEIN_SURF_COLOR: str = "lightgray"
DEFAULT_PROTEIN_SURF_OPACITY: float = 0.35
DEFAULT_SURF_PROBE: float = 1.4
DEFAULT_SURF_LAYER: str = "front"
DEFAULT_VOID_COLOR: str = "peru"

DEFAULT_NCI_ISOVALUE: float = 0.3
DEFAULT_NCI_MODE: str = "mapped"
DEFAULT_NCI_OPACITY: float = 0.9

DEFAULT_PROTEIN_OUTLINE_COLOR: str = "darkslategray"
DEFAULT_PROTEIN_OUTLINE_WIDTH: float = 1.5


# ---------------------------------------------------------------------------
# Per-surface parameter dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MOParams:
    """Parameters for MO (molecular orbital) surface rendering.

    Parameters
    ----------
    isovalue:
        Isovalue at which to extract the MO surface.
    pos_color:
        Color for the positive-phase lobe (hex or CSS4 name).
    neg_color:
        Color for the negative-phase lobe (hex or CSS4 name).
    """

    isovalue: float = DEFAULT_MO_ISOVALUE
    pos_color: str = DEFAULT_MO_POS_COLOR
    neg_color: str = DEFAULT_MO_NEG_COLOR


@dataclass(frozen=True)
class DensParams:
    """Parameters for electron density surface rendering.

    Parameters
    ----------
    isovalue:
        Isovalue at which to extract the density isosurface.
    color:
        Fill color for the density contour (hex or CSS4 name).
    """

    isovalue: float = DEFAULT_DENS_ISOVALUE
    color: str = DEFAULT_DENS_COLOR


@dataclass(frozen=True)
class ESPParams:
    """Parameters for scalar-mapped cube isosurface rendering (``--esp`` / ``--cube-map``).

    Parameters
    ----------
    isovalue:
        Isovalue of the surface cube onto which the property cube is mapped.
    palette:
        Optional default colormap palette when ``cfg.cmap_palette`` is unset
        (``None`` falls back to ``DEFAULT_ESP_PALETTE``).
    """

    isovalue: float = DEFAULT_ESP_ISOVALUE
    palette: str | None = None


@dataclass(frozen=True)
class SurfParams:
    """Parameters for smooth external molecular surface rendering (``--surf``)."""

    indices: tuple[int, ...] | None = None  # 0-indexed node IDs, or None for all real atoms
    color: str = DEFAULT_SURF_COLOR
    probe: float = DEFAULT_SURF_PROBE
    layer: str | None = None  # None = auto ("front")
    opacity: float | None = None  # None = inherit surf_opacity / surface_opacity / default
    outline_width: float | None = None  # None = inherit surface_outline_width; 0.0 = explicit off
    outline_color: str | None = None  # None = inherit surface_outline_color
    mode: str | None = None  # protein surface scalar mode: None (plain) | "hydrophobicity"
    include_polymer: bool = False  # True to include ProteinData polymer atoms on protein inputs


@dataclass(frozen=True)
class VoidParams:
    """Parameters for 3D rolling-ball enclosed void surface rendering (``--void``).

    ``probe`` is always the inner rolling probe radius (Å; ``None`` = auto),
    ``probe_out`` is always the outer window-sealing probe radius (Å; ``None``
    = auto minimax bottleneck), and ``trim`` is the open-window frontier trim
    (Å; ``None`` = auto).
    """

    indices: tuple[int, ...] | None = None  # 0-indexed host node IDs, or None for all real atoms
    color: str = DEFAULT_VOID_COLOR
    probe: float | None = None  # inner rolling probe radius (Å); None = auto
    probe_out: float | None = None  # outer window-sealing probe (Å); None = auto minimax
    trim: float | None = None  # frontier trim at open windows (Å); None = auto
    min_volume: float = 4.0  # minimum cavity volume noise floor (Å³)
    grid_n: int = 48  # base grid resolution along longest axis
    opacity: float | None = None  # None = inherit void_opacity / surface_opacity / default
    outline_width: float | None = None  # None = inherit surface_outline_width; 0.0 = explicit off
    outline_color: str | None = None  # None = inherit surface_outline_color
    include_polymer: bool = False  # True to include ProteinData polymer atoms on protein inputs


@dataclass(frozen=True)
class NCIParams:
    """Parameters for NCI (non-covalent interaction) surface rendering.

    Parameters
    ----------
    isovalue:
        Reduced density gradient isovalue for the NCI flood-fill.
    color:
        Fallback fill color when ``color_mode`` is ``'uniform'`` (hex or CSS4 name).
    color_mode:
        How to assign colors to each NCI lobe:
        ``'mapped'`` (default) maps per-point sign(lambda2)*rho pure-SVG vector bands,
        ``'avg'`` uses the mean sign(lambda2)*rho value per lobe,
        ``'uniform'`` uses ``color`` for every lobe.
    dens_cutoff:
        Optional density magnitude cutoff; voxels with density magnitude (abs(rho)) above this are
        excluded (useful for non-NCIPLOT cubes where nuclear contributions
        are not pre-removed).
    """

    isovalue: float = DEFAULT_NCI_ISOVALUE
    color: str = "forestgreen"
    color_mode: str = DEFAULT_NCI_MODE
    dens_cutoff: float | None = None


@dataclass
class SurfaceCache:
    """Run-owned typed cache for rotation-invariant surface geometry and raycast helpers.

    One fresh instance is allocated per bound surface per render or GIF call so
    derived grids, lobe indices, and bounding envelopes are reused across frames
    without retaining cross-render state or untyped string-keyed dictionaries.
    """

    fixed_bounds: tuple[float, float, float, float] | None = None
    bounding_radius: float | None = None
    prepared_cubes: dict[tuple[str, float | None, bool], CubeData] = field(default_factory=dict)
    refined_cubes: dict[tuple[int, int, tuple[int, ...]] | tuple[int, int, float, int], CubeData] = field(
        default_factory=dict
    )
    binary_cubes: dict[tuple[int, int, float], CubeData] = field(default_factory=dict)
    active_cells: dict[tuple[tuple[int, int, int], float], _ActiveIsosurfaceCells | None] = field(default_factory=dict)
    upper_dens: float | None = None
    esp_range: tuple[float, float] | None = None
    mo_lobes_3d: list[Lobe3D] | None = None
    mo_lobe_pos: list[np.ndarray] | None = None
    mo_lobe_batches: dict[tuple[tuple[int, int, int], float], MOLobeBatch] = field(default_factory=dict)
    nci_mode: str | None = None
    nci_iso: float | None = None
    nci_regions: list[Lobe3D] | None = None
    nci_lobe_pos: list[np.ndarray] | None = None
    nci_color_range: tuple[float, float] | None = None
    nci_worker_data: dict[tuple[str, float, float | None], tuple[CubeData, CubeData, MOLobeBatch | None]] = field(
        default_factory=dict
    )
    surf_atoms: tuple[np.ndarray, np.ndarray] | None = None
    surf_scalars: tuple[np.ndarray | None, tuple[float, float] | None] | None = None
    protein_surf_specs: dict[
        str | None,
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            str,
            tuple[float, float] | None,
            np.ndarray | None,
            tuple[str, ...] | None,
        ],
    ] = field(default_factory=dict)
    cavity_vol: CavityVolume3D | None = None
    cavity_vol_computed: bool = False


@dataclass
class HighlightGroup:
    """A group of atoms (and optionally protein residues) to highlight with a specific color."""

    indices: list[int]  # 0-indexed atom indices
    color: str  # resolved hex color
    residue_keys: frozenset[tuple[str, int, str]] = frozenset()
    _index_set: set[int] = field(default_factory=set, repr=False, init=False)

    def __post_init__(self) -> None:
        """Pre-compute index set for O(1) membership checks."""
        self._index_set = set(self.indices)


@dataclass
class OverlayConfig:
    """Per-overlay style overrides.

    Scalar fields (``color``, ``atom_scale``, ``bond_width``, stroke / outline
    variants) are the CLI- and preset-friendly shortcuts.  All are absolute —
    same semantics as :class:`RenderConfig` — and ``None``/empty means inherit
    the primary.  For fields without a dedicated shortcut (``bond_gap``,
    gradient strengths, ``skeletal_style``, ...), set ``config`` to a full
    :class:`RenderConfig`; it's attached as a :class:`StyleRegion` over the
    overlay's node IDs at merge time.  Scalar shortcuts still win over values
    inside ``config`` because the renderer applies per-node / per-edge override
    attributes on top of the style-region config.
    Canvas, fog and surface settings remain global on the primary config.
    """

    color: str = "mediumorchid"
    opacity: float | None = None
    atom_scale: float | None = None
    atom_stroke_width: float | None = None
    atom_stroke_color: str | None = None  # "atom" literal = use per-element fill
    bond_width: float | None = None
    bond_color: str | None = None  # explicit; overrides the auto-darkened `color`
    bond_outline_width: float | None = None
    bond_outline_color: str | None = None
    unbond: list[str] = field(default_factory=list)  # overlay-only bond-hide rules
    bond: list[str] = field(default_factory=list)  # overlay-only bond force-show / add
    show: list[str] = field(default_factory=list)  # visibility filter (selector grammar)
    ts_bonds: list[tuple[int, int]] = field(default_factory=list)  # 0-indexed pairs in the overlay's own atom list
    config: "RenderConfig | None" = None  # full escape hatch; see class docstring


@dataclass
class RenderConfig:
    """Rendering settings."""

    canvas_size: int = 800
    padding: float = 20.0
    atom_scale: float = 1.0
    radius_scale: list[tuple[str | list[int], float]] = field(
        default_factory=list
    )  # per-atom radius scale: [("N,M", 2.0), ([1,2], 3.0), ...]
    atom_stroke_width: float = 1.5
    atom_stroke_color: str = "black"  # "atom" = use per-atom element color
    atom_wash: float = 0.0  # blend atom fill toward white (0=none, 0.78=graph-style tint)
    atoms_above_bonds: bool = False  # draw atoms after all bonds for diagram aesthetic
    bond_width: float = 5.0
    bond_color: str = "#333333"
    # TS / NCI / haptic styling. *_color sets a flat stroke; *_element splits
    # each dash/dot into atom-coloured halves (needs bond_color_by_element).
    # *_dash = (length, gap) and *_width are bond_width multipliers.
    ts_color: str | None = None
    ts_element: bool = False
    ts_dash: tuple[float, float] = (1.2, 2.2)
    ts_width: float = 1.2
    nci_color: str | None = None  # also applies to haptic
    nci_element: bool = False
    nci_dash: tuple[float, float] = (0.08, 2.0)
    nci_width: float = 1.0
    bond_gap: float = 0.6  # multi-bond spacing as fraction of bond_width
    bond_color_by_element: bool = False  # color bonds by endpoint atom colors
    bond_gradient: bool = False  # cylinder shading on bonds (perpendicular gradient for 3D tube look)
    bond_gradient_strength: float = 0.3  # lighten/darken strength for bond shading (cf. vdw_gradient_strength)
    bond_outline_color: str = "#000000"  # stroke colour drawn behind bonds
    bond_outline_width: float = 0.0  # absolute px; 0 = off, visible border = this value on each side
    gradient: bool | Literal["smooth", "bands"] = False  # True is the existing smooth shading
    gradient_bands: int = 3  # number of shades when gradient="bands"
    atom_gradient_strength: float = 1.0  # atom gradient intensity
    hue_shift_factor: float = 0.2
    light_shift_factor: float = 0.2
    saturation_shift_factor: float = 0.2
    fog: bool = False
    fog_strength: float = 0.8
    fog_color: str | None = None  # None = derive from background (pulled toward grey)
    hide_bonds: bool = False
    unbond: list[str] = field(default_factory=list)  # raw specs: ["M-L", "sbm", "1-3"]
    bond: list[str] = field(default_factory=list)  # raw index pairs: ["4-5"]
    haptic: bool = False  # replace pi-coordination bonds with single metal-to-centroid bond
    hide_h: bool = False
    show_h_indices: list[int] = field(default_factory=list)
    auto_hide_h: bool = True  # CLI default --hy=None hides C-H; set False in presets that want H always visible
    bond_orders: bool = True
    ts_bonds: list[tuple[int, int]] = field(default_factory=list)  # 0-indexed pairs
    nci_bonds: list[tuple[int, int]] = field(default_factory=list)  # 0-indexed pairs
    show_vdw: bool | None = None  # draw VdW sphere overlay (None auto-enables iff vdw_indices is non-empty)
    vdw_indices: list[int] | None = None  # 0-indexed subset when show_vdw=True; None = all atoms
    vdw_opacity: float = 0.5
    vdw_scale: float = 1.0
    vdw_gradient_strength: float = 1.6  # strength for VdW sphere gradient darken
    vdw_interlocking: bool = False  # interlocked silhouettes for the --vdw overlay layer
    atom_interlocking: bool = False  # interlocked silhouettes for primary atom spheres (e.g. --config vdw)
    vdw_interlock_samples: int = (
        64  # perimeter samples per sphere on the silhouette great circle (shared by both paths)
    )
    vdw_outline_width: float | None = None  # overlay outline width; None inherits atom_stroke_width, 0 = no outline
    vdw_outline_color: str | None = None  # overlay outline colour; None inherits atom_stroke_color
    vdw_h_scale: float = 0.7  # hydrogen radius shrink on the --vdw overlay; independent of primary h_scale
    h_scale: float = 0.6  # hydrogen radius shrink for primary atom rendering (~0.6 ball-and-stick, ~0.8 CPK)
    auto_orient: bool = False
    # Kabsch/MCS alignment applied when merging an overlay or ensemble frames.
    # Disable with --no-align to keep each structure's raw coordinates.
    auto_align: bool = True
    background: str = "#ffffff"
    transparent: bool = False
    dpi: int = 300
    fixed_span: float | None = None  # fixed viewport span (disables auto-fit)
    fixed_center: tuple[float, float] | None = None  # fixed XY center (disables auto-center)
    color_overrides: dict[str, str] | None = None  # element symbol → hex color
    mol_color: str | None = None  # flat color for all atoms + bonds (overrides CPK; highlight paints on top)
    # Surface rendering (shared styling; per-layer opacities optional when surfaces coexist)
    surface_opacity: float | None = None  # None = per-wrapper default (0.7 cubes/void/small-mol surf, nci_opacity NCI)
    surface_style: str = "banded"  # "banded" | "smooth" | "flat" | "creased" | "schematic" | "mesh" | "contour" | "dot"
    surface_bands: int | None = None  # optional override for shaded bands / stylised contour ring count
    surface_gradient_strength: float = 1.25  # contrast range for shaded surface gradients (0 = flat)
    surface_outline_width: float = 0.0  # 0 = no outline (MO, density, ESP, pores, NCI, surf, void)
    surface_outline_color: str = "#000000"
    surf_color: str | None = None  # None = auto ("lightgray" protein, "steelblue" small mol), or "hydrophobicity"
    surf_probe: float = DEFAULT_SURF_PROBE
    surf_layer: str | None = None  # None = auto ("front" small mol, "back" protein)
    surf_opacity: float | None = (
        None  # None = auto (0.35 protein, 0.7 small mol; inherits surface_opacity if sole surf)
    )
    void_color: str = DEFAULT_VOID_COLOR
    void_probe: float | None = None
    void_opacity: float | None = None  # None = inherits surface_opacity if no cube active, else 0.7
    # Annotations and measurements
    annotations: list[Annotation] = field(default_factory=list)
    show_indices: bool = False
    idx_format: str = "sn"  # "sn" (C1) | "s" (C) | "n" (1) — 1-indexed numbers
    label_font_size: float = 11.0
    label_color: str = "#222222"
    label_offset: float = 0.5  # perpendicular label offset as a fraction of font size (bond: -, dihedral: +)
    # Per-atom fill opacity override (0-indexed).  Affects the atom circle only;
    # adjacent bonds remain fully opaque so connectivity stays readable.
    atom_opacity: dict[int, float] = field(default_factory=dict)
    # Atom property colormap (--cmap)
    atom_cmap: dict[int, float] | None = None
    # Bond property colormap: 0-indexed pairs; missing pairs render as dotted NCI edges.
    bond_cmap: dict[tuple[int, int], float] | None = None
    cmap_range: tuple[float, float] | None = None
    cmap_symm: bool = False  # symmetric range about 0: [-max(|v|), +max(|v|)]
    cmap_unlabeled: str = "#ffffff"  # fill for atoms absent from cmap file
    cmap_palette: str | None = None
    cbar: bool = False  # show a vertical colorbar on the right
    cbar_unit: str | None = None  # optional unit label drawn above the colorbar
    # Surface parameter defaults (populated from preset by build_config)
    mo_isovalue: float = DEFAULT_MO_ISOVALUE
    mo_pos_color: str = DEFAULT_MO_POS_COLOR
    mo_neg_color: str = DEFAULT_MO_NEG_COLOR
    dens_isovalue: float = DEFAULT_DENS_ISOVALUE
    dens_color: str = DEFAULT_DENS_COLOR
    nci_isovalue: float = DEFAULT_NCI_ISOVALUE
    nci_mode: str = DEFAULT_NCI_MODE
    nci_opacity: float = DEFAULT_NCI_OPACITY
    # Highlight (atom group coloring)
    highlight_groups: list[HighlightGroup] = field(default_factory=list)
    highlight_colors: list[str] = field(
        default_factory=lambda: [
            "orchid",
            "mediumseagreen",
            "goldenrod",
            "coral",
            "mediumpurple",
            "hotpink",
        ]
    )
    # Depth of field
    dof: bool = False
    dof_strength: float = 3.0  # max blur stdDeviation in SVG units
    # Atom glow (blurred duplicate circle rendered under selected atoms)
    glow_indices: list[int] = field(default_factory=list)  # 0-indexed
    glow_strength: float = 5.0
    # Overlay (nested sub-config so new per-overlay knobs slot in without churn)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    # Skeletal formula line rendering
    skeletal_style: bool = False
    skeletal_label_color: str | None = None  # override all element labels (None = per-element CPK)
    # Crystal / periodic structure
    show_cell: bool = True
    cell_color: str = "#333333"
    cell_line_width: float = 2.0
    periodic_image_opacity: float = 0.5
    axis_colors: tuple[str, str, str] = (
        "firebrick",
        "forestgreen",
        "royalblue",
    )  # firebrick, forestgreen, royalblue
    axis_width_scale: float = 3.0  # multiplier on cell_line_width for axis stroke width
    # Arbitrary vector arrows (--vector)
    vectors: list[VectorArrow] = field(default_factory=list)
    vector_scale: float = 1.0  # global length multiplier applied to all vectors
    vector_color: str = "firebrick"  # default arrow color (firebrick) when not specified per-arrow
    # Convex hull facets (low-alpha plane behind molecule)
    show_convex_hull: bool = False
    hull_opacity: float = 0.2
    hull_colors: list[str] = field(
        default_factory=lambda: [
            "steelblue",
            "firebrick",
            "mediumseagreen",
            "mediumpurple",
            "darkgoldenrod",
            "cadetblue",
        ]
    )
    hull_atom_indices: list[int] | list[list[int]] | None = None
    # If None, hull uses all non-dummy atoms. If a flat list of ints, one subset (e.g. ring carbons).
    # If a list of lists, multiple subsets: each inner list is 0-based atom indices for one hull.
    # Auto-set True for "faces"/"pores"/"rings" modes — tells renderer to use
    # ordered polygon (triangle fan) instead of convex hull for each subset.
    hull_ordered: bool = False
    # Non-bond hull edges (1-skeleton) drawn as thin lines for better 3D perception.
    # Edge color is auto-derived as a darkened shade of the hull fill color.
    show_hull_edges: bool = True
    hull_edge_width_ratio: float = 0.4  # stroke width = bond_width * this
    pore_spheres: bool = False  # draw inscribed sphere at each pore centroid
    pore_sphere_opacity: float = 0.5
    pore_sphere_color: str = "darkgoldenrod"  # warm antique gold default
    # Style regions: render subsets of atoms with a different preset/config
    style_regions: list[StyleRegion] = field(default_factory=list)
    # Preset-defined regions: {"M": "flat"} or {"M": {"atom_scale": 4.0}} resolved at render time
    region_specs: dict[str, str | dict] | None = None
    # Protein macromolecular rendering (native ribbons + depth-interleaved ligands/pocket)
    protein_style: str = "cartoon"  # cartoon | cylinders | tube
    protein_color: str = "auto"  # auto | ss | chain | rainbow | plddt | <palette> | <color(s)>
    protein_colors: list[str] | None = None  # optional palette for ss (H, E, C) or chain cycling
    protein_opacity: float | None = None  # ribbon opacity (None = 1.0 full, auto-softens to 0.65 under --focus)
    protein_outline_width: float | None = None  # ribbon outline px (None = default 1.5, 0 = off)
    protein_outline_color: str = DEFAULT_PROTEIN_OUTLINE_COLOR  # ribbon outline color (independent of surface outline)
    protein_focus: str | None = None  # None (full protein) | "ligand" | specific resname e.g. "6IC"
    protein_pocket_labels: bool = False  # clean haloed residue labels on pocket side chains
    sidechain_blend: bool = True  # softly mute pocket/sidechain heteroatoms (50% toward ribbon colour)

    def __post_init__(self) -> None:
        """Resolve omitted ``show_vdw`` from ``vdw_indices``."""
        if self.show_vdw is None:
            self.show_vdw = bool(self.vdw_indices)


@dataclass
class StyleRegion:
    """A subset of atoms rendered with a different visual style.

    Only per-atom/bond fields are used (atom_scale, gradient, bond_width,
    etc.); global fields (canvas_size, background, fog, surfaces) are
    taken from the base config.
    """

    indices: list[int]  # 0-indexed atom indices
    config: RenderConfig  # resolved config for this region
    _index_set: set[int] = field(default_factory=set, repr=False, init=False)

    def __post_init__(self):
        """Pre-compute index set for O(1) membership checks."""
        self._index_set = set(self.indices)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


class SVGResult:
    """Wraps a rendered SVG string with Jupyter display and file-save support."""

    def __init__(self, svg: str) -> None:
        self._svg = svg

    def __str__(self) -> str:
        """Return the raw SVG string."""
        return self._svg

    def _repr_svg_(self) -> str:
        """Return the SVG string for Jupyter inline display, scaled to max 500 px wide."""
        return re.sub(
            r'(<svg\b[^>]*?)\s+width="[^"]*"\s+height="[^"]*"',
            r'\1 width="500" height="auto"',
            self._svg,
            count=1,
        )

    def save(self, path: str | os.PathLike) -> None:
        """Write the SVG to *path* (must end with ``.svg``)."""
        Path(path).write_text(self._svg)


class GIFResult:
    """Wraps a rendered GIF path with Jupyter inline display support."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._bytes: bytes | None = None

    @property
    def path(self) -> Path:
        """Path to the GIF file on disk."""
        return self._path

    def __repr__(self) -> str:
        """Return a string representation of the GIFResult."""
        return f"GIFResult(path={self._path!r})"

    def __bytes__(self) -> bytes:
        """Return the raw GIF bytes."""
        if self._bytes is None:
            self._bytes = self._path.read_bytes()
        return self._bytes

    def save(self, path: str | os.PathLike) -> None:
        """Write the GIF to *path*."""
        data = bytes(self)
        Path(path).write_bytes(data)

    def _repr_html_(self) -> str:
        """Embed the GIF inline in Jupyter, capped to 500 px wide."""
        data = base64.b64encode(bytes(self)).decode("ascii")
        return f'<img src="data:image/gif;base64,{data}" width="500" style="height:auto"/>'
