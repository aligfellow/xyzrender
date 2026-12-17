"""Internal surface orchestration and low-level surface builders.

High-level callers render surfaces through :func:`xyzrender.render` and
:func:`xyzrender.render_gif`.  The ``compute_*_surface()`` helpers in this
module resolve standalone view orientation, project volumetric or molecular
surfaces, populate an optional :class:`~xyzrender.types.SceneState`, and return
the computed surface object without mutating reusable :class:`RenderConfig`
preferences.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import numpy as np

from xyzrender.types import (
    DEFAULT_PROTEIN_SURF_COLOR,
    DEFAULT_PROTEIN_SURF_OPACITY,
    DEFAULT_SURF_COLOR,
    DEFAULT_SURF_LAYER,
    DEFAULT_SURFACE_OPACITY,
    ESPParams,
    MOParams,
    NCIParams,
    SurfParams,
    VoidParams,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence

    import networkx as nx

    from xyzrender.config import SurfaceOverrides
    from xyzrender.contours import SurfaceContours
    from xyzrender.cube import CubeData
    from xyzrender.cube_surfaces import ESPSurface, NCIContours
    from xyzrender.types import DensParams, Molecule, RenderConfig, ScalarLegend, SceneState, SurfaceCache
    from xyzrender.utils import RigidTransform

# Shared framing & surface cropping constants for protein --focus / --surf
PROTEIN_FOCUS_PAD: float = 4.2
PROTEIN_FOCUS_SURF_MARGIN: float = 1.40
PROTEIN_FOCUS_SURF_PAD: float = 2.5

_DEFAULT_HYDROPHOBICITY_PALETTE: str = "vik"
_HYDROPHOBICITY_RANGE: tuple[float, float] = (-4.5, 4.5)


@dataclass(frozen=True, slots=True)
class SurfaceAtoms:
    """Posed atom arrays and optional scalar/categorical colouring metadata for ``--surf``."""

    positions: np.ndarray
    radii: np.ndarray
    scalars: np.ndarray | None = None
    palette: str = "viridis"
    scalar_range: tuple[float, float] | None = None
    atom_groups: np.ndarray | None = None
    group_colors: tuple[str, ...] | None = None


@dataclass(frozen=True)
class BoundSurface:
    """Admitted scalar field or geometry surface with resolved parameters and pose."""

    cube: CubeData | None
    params: MOParams | DensParams | ESPParams | NCIParams | SurfParams | VoidParams
    pose: RigidTransform
    aux_cube: CubeData | None = None  # secondary cube (ESP potential or NCI gradient/dg cube)
    iso_was_explicit: bool = False


def resolve_surface_nodes(
    spec: bool | str | list[int] | None,
    graph: nx.Graph,
    *,
    what: str = "surf",
) -> tuple[int, ...] | None:
    """Resolve ``surf`` / ``void`` atom selector into sorted 0-indexed real node IDs (or ``None`` for all)."""
    if spec is None or spec is True or spec == "":
        return None
    if not spec:
        return ()
    from xyzrender.selectors import nodes_by_original_index, resolve_atom_indices

    if isinstance(spec, str):
        import re

        orig_to_nodes = nodes_by_original_index(graph)
        raw_nodes: set[int] = set()
        for part in spec.split(","):
            stripped = part.strip()
            if not stripped:
                continue
            if re.fullmatch(r"\d+(-\d+)?", stripped):
                if "-" in stripped:
                    a, b = stripped.split("-")
                    start, end = int(a), int(b)
                    if start < 1 or end < start:
                        msg = f"{what}: invalid atom range {stripped!r}"
                        raise ValueError(msg)
                    wanted = range(start - 1, end)
                else:
                    idx = int(stripped)
                    if idx < 1:
                        msg = f"{what}: atom index must be an integer >= 1, got {idx}"
                        raise ValueError(msg)
                    wanted = (idx - 1,)
                for orig in wanted:
                    matched = orig_to_nodes.get(orig)
                    if not matched:
                        msg = f"{what}: atom {orig + 1} is out of range or was excluded from the render"
                        raise ValueError(msg)
                    raw_nodes.update(matched)
            else:
                raw_nodes |= resolve_atom_indices(stripped, graph)
        nodes = tuple(
            sorted(n for n in raw_nodes if graph.nodes[n].get("symbol") != "*" and not graph.nodes[n].get("image"))
        )
        if not nodes:
            msg = f"{what}: selector {spec!r} matched no atoms in the render"
            raise ValueError(msg)
        return nodes

    orig_to_nodes = nodes_by_original_index(graph)

    resolved: list[int] = []
    for idx in spec:
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 1:
            msg = f"{what}: atom index must be an integer >= 1, got {idx!r}"
            raise ValueError(msg)
        matched = orig_to_nodes.get(idx - 1)
        if not matched:
            msg = f"{what}: atom {idx} is out of range or was excluded from the render"
            raise ValueError(msg)
        resolved.extend(matched)
    return tuple(sorted(set(resolved)))


def _load_cube_input(
    mol_cube: CubeData | None,
    arg: bool | str | os.PathLike | CubeData | None,
    *,
    what: str,
) -> CubeData:
    """Resolve an in-memory ``CubeData``, external ``.cube`` path, or the model's loaded cube."""
    from xyzrender.cube import CubeData, parse_cube

    if isinstance(arg, CubeData):
        return arg
    if arg is None or arg is True:
        if mol_cube is None:
            msg = f"{what}= requires a .cube or .cub file loaded via load() (or pass a cube path directly)"
            raise ValueError(msg)
        return mol_cube
    return parse_cube(str(arg))


def cube_supplies_density(
    cube: object,
    cube_map: object,
    esp: object,
    nci_surf: object,
    *,
    mo: bool = False,
    dens: bool = False,
) -> bool:
    """Return True when ``cube=`` supplies the primary grid for ``mo``/``dens``/``esp``/``nci_surf``."""
    return (
        cube is not None
        and cube is not False
        and cube_map is None
        and (
            (cube is not True and (mo or dens))
            or esp is not None
            or (nci_surf is not None and not isinstance(nci_surf, tuple))
        )
    )


def resolve_cube_surface(
    mol: Molecule,
    cfg: RenderConfig,
    overrides: SurfaceOverrides,
    *,
    cube: bool | str | os.PathLike | CubeData | None = None,
    cube_map: str | os.PathLike | CubeData | None = None,
    mo: bool = False,
    dens: bool = False,
    esp: str | os.PathLike | CubeData | None = None,
    nci_surf: str
    | os.PathLike
    | CubeData
    | tuple[str | os.PathLike | CubeData, str | os.PathLike | CubeData]
    | None = None,
) -> BoundSurface | None:
    """Resolve generic ``cube``/``cube_map`` or a chemistry wrapper into one ``BoundSurface``.

    Generic ``cube`` / ``cube_map`` forms the base layer; ``dens``, ``esp``, ``mo``,
    and ``nci_surf`` are thin chemistry-default wrappers over the same bound-surface
    primitives (shared by both static ``render()`` and rotating ``render_gif()``).
    """
    from xyzrender.colors import DEFAULT_CMAP_PALETTE, DEFAULT_ESP_PALETTE
    from xyzrender.config import build_surface_params, normalize_cube_color
    from xyzrender.cube import binary_level_bounds
    from xyzrender.types import DensParams

    has_esp = esp is not None
    has_nci = nci_surf is not None
    cube_supplies_dens = cube_supplies_density(cube, cube_map, esp, nci_surf, mo=mo, dens=dens)
    has_cube = ((cube is not None and cube is not False) or cube_map is not None) and not cube_supplies_dens
    if has_cube:
        cols = normalize_cube_color(overrides.cube_color)
        surf_cube = _load_cube_input(mol.cube_data, True if (cube is None or cube is False) else cube, what="cube")
        bin_bounds = binary_level_bounds(surf_cube.grid_data)
        default_iso = 0.5 * (bin_bounds[0] + bin_bounds[1]) if bin_bounds is not None else cfg.dens_isovalue

        if cube_map is not None:
            if cols is not None:
                raise ValueError(
                    "cube_color applies to single-color or bipolar cubes; use --cmap-palette for --esp / --cube-map"
                )
            if cfg.cmap_range is not None and cfg.cmap_symm:
                raise ValueError("--cmap-range and --cmap-symm are mutually exclusive")
            prop_cube = _load_cube_input(None, cube_map, what="cube_map")
            iso = overrides.iso if overrides.iso is not None else default_iso
            params = ESPParams(isovalue=iso, palette=cfg.cmap_palette or DEFAULT_CMAP_PALETTE)
            return bind_surface(mol, surf_cube, params, aux_cube=prop_cube)

        if cols is not None and len(cols) == 2:
            iso = overrides.iso if overrides.iso is not None else cfg.mo_isovalue
            return bind_surface(mol, surf_cube, MOParams(isovalue=iso, pos_color=cols[0], neg_color=cols[1]))

        iso = overrides.iso if overrides.iso is not None else default_iso
        color = cols[0] if cols is not None else cfg.dens_color
        return bind_surface(mol, surf_cube, DensParams(isovalue=iso, color=color))

    has_mo = bool(mo)
    has_dens = bool(dens)
    if not (has_mo or has_dens or has_esp or has_nci):
        return None

    cube_data = _load_cube_input(mol.cube_data, cube, what="cube") if cube_supplies_dens else mol.cube_data
    if isinstance(nci_surf, tuple) and len(nci_surf) != 2:
        raise ValueError("nci_surf=(dens_cube, grad_cube) tuple must contain exactly 2 paths")
    if has_esp and cube_data is None:
        raise ValueError("esp= requires a density .cube/.cub file loaded via load() (or pass cube=dens_cube)")
    if has_nci and not isinstance(nci_surf, tuple) and cube_data is None:
        raise ValueError(
            "nci_surf= requires a density .cube/.cub file loaded via load() "
            "(or pass cube=dens_cube / nci_surf=(dens_cube, grad_cube))"
        )

    mo_p, dens_p, esp_p, nci_p = build_surface_params(
        cfg,
        overrides,
        has_mo=has_mo,
        has_dens=has_dens,
        has_esp=has_esp,
        has_nci=has_nci,
    )
    if mo_p is not None:
        return bind_surface(mol, cube_data, mo_p)
    if dens_p is not None:
        return bind_surface(mol, cube_data, dens_p)
    if esp_p is not None and esp is not None:
        if cfg.cmap_range is not None and cfg.cmap_symm:
            raise ValueError("--cmap-range and --cmap-symm are mutually exclusive")
        esp_cube = _load_cube_input(None, esp, what="esp")
        esp_p = replace(esp_p, palette=cfg.cmap_palette or DEFAULT_ESP_PALETTE)
        return bind_surface(mol, cube_data, esp_p, aux_cube=esp_cube)
    if nci_p is not None and nci_surf is not None:
        if isinstance(nci_surf, tuple):
            nci_d, nci_g = cast("tuple[str | os.PathLike | CubeData, str | os.PathLike | CubeData]", nci_surf)
            nci_dens_cube = _load_cube_input(None, nci_d, what="nci_surf")
            nci_grad_cube = _load_cube_input(None, nci_g, what="nci_surf")
            return bind_surface(
                mol, nci_dens_cube, nci_p, aux_cube=nci_grad_cube, iso_was_explicit=overrides.iso is not None
            )
        nci_cube = _load_cube_input(None, nci_surf, what="nci_surf")
        return bind_surface(mol, cube_data, nci_p, aux_cube=nci_cube, iso_was_explicit=overrides.iso is not None)
    return None


def _pick_opacity(*candidates: float | None) -> float:
    """Return the first non-``None`` opacity candidate, else ``DEFAULT_SURFACE_OPACITY``."""
    return next((v for v in candidates if v is not None), DEFAULT_SURFACE_OPACITY)


def resolve_protein_surface_target(
    spec: bool | str | list[int] | None,
    graph: nx.Graph,
    *,
    what: str = "surf",
) -> tuple[bool, tuple[int, ...] | None]:
    """Resolve a protein ``surf`` / ``void`` selector into ``(include_polymer, graph_indices)``."""
    from xyzrender.protein import VALID_PROTEIN_SURF_MODES

    if spec is False:
        return False, ()
    if spec is None or spec is True or spec == "":
        return True, None
    if isinstance(spec, str):
        include_polymer = False
        extra_nodes: set[int] = set()
        parts = [p.strip() for p in spec.split(",") if p.strip()]
        if not parts:
            return True, None
        for part in parts:
            low = part.lower()
            if low in VALID_PROTEIN_SURF_MODES:
                if what == "surf":
                    msg = (
                        f"surf: use --surf-color {low} (or surf_color={low!r}) "
                        f"instead of --surf {part}; --surf selects atoms "
                        f"(e.g. 'protein', 'ligand', a ligand resname, 'all', or indices)"
                    )
                else:
                    msg = (
                        f"{what}: {part!r} is a surface coloring mode, not an atom selector; "
                        f"--{what} selects atoms (e.g. 'protein', 'ligand', a ligand resname, 'all', or indices)"
                    )
                raise ValueError(msg)
            if low == "protein":
                include_polymer = True
            elif low in {"all", "*"}:
                include_polymer = True
                extra_nodes.update(
                    nid
                    for nid, d in graph.nodes(data=True)
                    if d.get("symbol") != "*" and not d.get("image") and d.get("protein_role") != "sidechain"
                )
            else:
                matched = resolve_surface_nodes(part, graph, what=what)
                if matched:
                    extra_nodes.update(matched)
        if include_polymer:
            extra_nodes = {nid for nid in extra_nodes if graph.nodes[nid].get("protein_role") != "sidechain"}
            return True, tuple(sorted(extra_nodes)) if extra_nodes else None
        if not extra_nodes:
            msg = f"{what}: selector {spec!r} matched no atoms in the render"
            raise ValueError(msg)
        return False, tuple(sorted(extra_nodes))
    return False, resolve_surface_nodes(spec, graph, what=what)


def _append_extra_surface_atoms(
    pos: np.ndarray,
    rad: np.ndarray,
    scalars: np.ndarray | None,
    graph: nx.Graph,
    indices: tuple[int, ...] | None,
    atom_groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Append selected real graph atoms (e.g. ligands/ions) to posed polymer surface arrays."""
    if not indices:
        return pos, rad, scalars, atom_groups
    _, ex_pos, ex_rad = surface_atom_arrays(graph, indices)
    if len(ex_pos) == 0:
        return pos, rad, scalars, atom_groups
    pos = np.vstack([pos, ex_pos]) if len(pos) > 0 else ex_pos
    rad = np.concatenate([rad, ex_rad]) if len(rad) > 0 else ex_rad
    if scalars is not None:
        scalars = np.concatenate([scalars, np.zeros(len(ex_pos), dtype=float)])
    if atom_groups is not None:
        atom_groups = np.concatenate([atom_groups, np.full(len(ex_pos), -1, dtype=np.int16)])
    return pos, rad, scalars, atom_groups


def protein_surf_arrays(
    cfg: RenderConfig,
    state: SceneState,
    *,
    mode: str | None = None,
    cache: SurfaceCache | None = None,
    graph: nx.Graph | None = None,
    extra_indices: tuple[int, ...] | None = None,
) -> SurfaceAtoms:
    """Return posed :class:`SurfaceAtoms` for a protein surface (uniform, hydrophobicity, or chain)."""
    from xyzrender.colors import DEFAULT_CMAP_PALETTE
    from xyzrender.protein import protein_chain_colors
    from xyzrender.protein_io import transform_protein_points

    assert state.protein_data is not None
    if cache is not None and mode in cache.protein_surf_specs:
        raw_pos, rad, scalars, palette, scalar_range, atom_groups, group_colors = cache.protein_surf_specs[mode]
    else:
        raw_pos, rad, vals = state.protein_data.all_polymer_atoms(prop=mode)
        scalars: np.ndarray | None = None
        atom_groups: np.ndarray | None = None
        group_colors: tuple[str, ...] | None = None
        if mode == "hydrophobicity":
            scalars = vals
            palette = cfg.cmap_palette or _DEFAULT_HYDROPHOBICITY_PALETTE
            scalar_range = cfg.cmap_range or _HYDROPHOBICITY_RANGE
        elif mode == "chain":
            atom_groups = vals.astype(np.int16) if vals is not None else None
            group_colors = protein_chain_colors(state.protein_data, cfg)
            palette = cfg.cmap_palette or DEFAULT_CMAP_PALETTE
            scalar_range = None
        else:
            palette = cfg.cmap_palette or DEFAULT_CMAP_PALETTE
            scalar_range = cfg.cmap_range
        if cache is not None:
            cache.protein_surf_specs[mode] = (raw_pos, rad, scalars, palette, scalar_range, atom_groups, group_colors)
    pos = transform_protein_points(raw_pos, state.protein_pose)
    if graph is not None and extra_indices:
        pos, rad, scalars, atom_groups = _append_extra_surface_atoms(
            pos, rad, scalars, graph, extra_indices, atom_groups
        )
    return SurfaceAtoms(
        positions=pos,
        radii=rad,
        scalars=scalars,
        palette=palette,
        scalar_range=scalar_range,
        atom_groups=atom_groups,
        group_colors=group_colors,
    )


def protein_focus_surf_bounds(
    graph: nx.Graph,
    cfg: RenderConfig,
    state: SceneState,
) -> tuple[float, float, float, float] | None:
    """Return focused XY ray-cast bounds ``(x_min, x_max, y_min, y_max)`` for a protein pocket SES."""
    if not cfg.protein_focus or state.protein_data is None:
        return None
    f_ids = list(state.protein_data.active_focus_nodes())
    f_pts = np.array([graph.nodes[nid]["position"] for nid in f_ids if nid in graph], dtype=float)
    if len(f_pts) == 0:
        return None
    lo_xy = f_pts[:, :2].min(axis=0)
    hi_xy = f_pts[:, :2].max(axis=0)
    cx = 0.5 * float(lo_xy[0] + hi_xy[0])
    cy = 0.5 * float(lo_xy[1] + hi_xy[1])
    half_span = 0.5 * float(max(hi_xy[0] - lo_xy[0], hi_xy[1] - lo_xy[1])) + PROTEIN_FOCUS_PAD
    r = half_span * PROTEIN_FOCUS_SURF_MARGIN + PROTEIN_FOCUS_SURF_PAD
    return (cx - r, cx + r, cy - r, cy + r)


def _resolve_surface_target(
    spec: bool | str | list[int] | None,
    graph: nx.Graph,
    pdata,
    *,
    what: str = "surf",
) -> tuple[bool, tuple[int, ...] | None]:
    """Resolve ``surf`` / ``void`` selector into ``(include_polymer, graph_indices)``."""
    if pdata is None:
        return False, resolve_surface_nodes(spec, graph, what=what)
    return resolve_protein_surface_target(spec, graph, what=what)


def build_mol_surface_params(
    cfg: RenderConfig,
    graph: nx.Graph,
    *,
    state: SceneState | None = None,
    surf: bool | str | list[int] | None = None,
    void: bool | str | list[int] | VoidParams | None = None,
    has_cube: bool = False,
) -> tuple[SurfParams | None, VoidParams | None]:
    """Construct validated :class:`SurfParams` and :class:`VoidParams` from config + selectors."""
    from xyzrender.colors import resolve_color

    pdata = state.protein_data if state is not None else None
    s_params: SurfParams | None = None
    v_params: VoidParams | None = None
    has_void_surf = void is not None and void is not False
    if surf is not None and surf is not False:
        from xyzrender.protein import VALID_PROTEIN_SURF_MODES

        include_polymer, indices = _resolve_surface_target(surf, graph, pdata, what="surf")
        is_protein_surf = pdata is not None and include_polymer
        surf_mode: str | None = None
        if cfg.surf_color is not None and cfg.surf_color.strip().lower() in VALID_PROTEIN_SURF_MODES:
            surf_mode = cfg.surf_color.strip().lower()
            if pdata is None:
                msg = f"surf_color={surf_mode!r} requires a protein structure"
                raise ValueError(msg)
            if not is_protein_surf:
                msg = (
                    f"surf_color={surf_mode!r} applies to protein polymer surfaces "
                    f"(use bare --surf, --surf protein, or --surf all)"
                )
                raise ValueError(msg)
            s_color = DEFAULT_PROTEIN_SURF_COLOR
        elif cfg.surf_color is not None:
            s_color = cfg.surf_color
        else:
            s_color = DEFAULT_PROTEIN_SURF_COLOR if is_protein_surf else DEFAULT_SURF_COLOR

        s_op = _pick_opacity(
            cfg.surf_opacity,
            None if (has_cube or has_void_surf) else cfg.surface_opacity,
            DEFAULT_PROTEIN_SURF_OPACITY if is_protein_surf else DEFAULT_SURFACE_OPACITY,
        )
        s_params = SurfParams(
            indices=indices,
            color=s_color,
            probe=cfg.surf_probe,
            layer=cfg.surf_layer or ("back" if is_protein_surf else DEFAULT_SURF_LAYER),
            opacity=s_op,
            mode=surf_mode,
            include_polymer=include_polymer,
        )
    if isinstance(void, VoidParams):
        v_op = _pick_opacity(void.opacity, cfg.void_opacity, None if has_cube else cfg.surface_opacity)
        v_params = replace(
            void,
            color=resolve_color(void.color),
            opacity=v_op,
            include_polymer=void.include_polymer or (pdata is not None and void.indices is None),
        )
    elif has_void_surf:
        v_op = _pick_opacity(cfg.void_opacity, None if has_cube else cfg.surface_opacity)
        v_poly, v_idx = _resolve_surface_target(void, graph, pdata, what="void")
        v_params = VoidParams(
            indices=v_idx,
            color=cfg.void_color,
            probe=cfg.void_probe,
            opacity=v_op,
            include_polymer=v_poly,
        )
    return s_params, v_params


def surface_atom_arrays(
    graph: nx.Graph,
    indices: tuple[int, ...] | None,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Return ``(sorted_node_ids, positions, vdw_radii)`` for selected non-ghost real atoms."""
    from xyzgraph import DATA

    if indices is None:
        nodes = sorted(n for n, d in graph.nodes(data=True) if d.get("symbol") != "*" and not d.get("image"))
    else:
        idx_set = set(indices)
        nodes = sorted(
            n for n, d in graph.nodes(data=True) if n in idx_set and d.get("symbol") != "*" and not d.get("image")
        )
    if not nodes:
        return [], np.zeros((0, 3), dtype=float), np.zeros(0, dtype=float)
    pos = np.array([graph.nodes[n]["position"] for n in nodes], dtype=float)
    rad = np.array([DATA.vdw.get(graph.nodes[n].get("symbol", "C"), 1.7) for n in nodes], dtype=float)
    return nodes, pos, rad


def _resolve_surf_scalars(
    graph: nx.Graph,
    nodes: list[int],
    cfg: RenderConfig,
    *,
    legend: ScalarLegend | None = None,
) -> tuple[np.ndarray | None, tuple[float, float] | None]:
    """Resolve per-atom scalar values (preserving ``STYLE_SOURCE`` for replicas)."""
    from xyzrender.cmap import cmap_value_range
    from xyzrender.types import STYLE_SOURCE

    if not cfg.atom_cmap or not nodes:
        return None, cfg.cmap_range
    vals = [cfg.atom_cmap.get(graph.nodes[n].get(STYLE_SOURCE, n)) for n in nodes]
    if not any(v is not None for v in vals):
        return None, cfg.cmap_range
    present = [float(v) for v in vals if v is not None]
    fill = float(np.median(present))
    scalars = np.array([fill if v is None else float(v) for v in vals], dtype=float)
    if legend is not None:
        scalar_range: tuple[float, float] = (legend.vmin, legend.vmax)
    else:
        scalar_range = cmap_value_range(
            cfg.atom_cmap.values(),
            cmap_range=cfg.cmap_range,
            cmap_symm=cfg.cmap_symm,
        )
    return scalars, scalar_range


def _surf_atom_arrays_and_scalars(
    graph: nx.Graph,
    cfg: RenderConfig,
    params: SurfParams,
    *,
    state: SceneState,
    cache: SurfaceCache | None = None,
    legend: ScalarLegend | None = None,
) -> SurfaceAtoms:
    """Resolve posed :class:`SurfaceAtoms` for any ``SurfParams``."""
    from xyzrender.colors import DEFAULT_CMAP_PALETTE

    is_protein_surf = state.protein_data is not None and params.include_polymer
    if is_protein_surf:
        return protein_surf_arrays(cfg, state, mode=params.mode, cache=cache, graph=graph, extra_indices=params.indices)
    nodes, pos, rad = surface_atom_arrays(graph, params.indices)
    if cache is not None and cache.surf_scalars is not None:
        scalars, scalar_range = cache.surf_scalars
    else:
        scalars, scalar_range = _resolve_surf_scalars(graph, nodes, cfg, legend=legend)
        if cache is not None:
            cache.surf_scalars = (scalars, scalar_range)
    return SurfaceAtoms(
        positions=pos,
        radii=rad,
        scalars=scalars,
        palette=cfg.cmap_palette or DEFAULT_CMAP_PALETTE,
        scalar_range=scalar_range,
    )


def compute_surf_surface(
    graph: nx.Graph,
    cfg: RenderConfig,
    params: SurfParams,
    *,
    state: SceneState,
    cache: SurfaceCache | None = None,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    legend: ScalarLegend | None = None,
) -> None:
    """Build a smooth external molecular surface (``--surf``) and append to ``state.mol_surfaces``."""
    from xyzrender.colors import resolve_color
    from xyzrender.config import effective_surface_opacity
    from xyzrender.mol_surface import build_molecular_surface

    is_protein_surf = state.protein_data is not None and params.include_polymer
    eff_bounds = fixed_bounds
    sa = _surf_atom_arrays_and_scalars(graph, cfg, params, state=state, cache=cache, legend=legend)
    if len(sa.positions) == 0:
        return
    if is_protein_surf and eff_bounds is None and cfg.protein_focus:
        eff_bounds = protein_focus_surf_bounds(graph, cfg, state)
    eff_op = (
        params.opacity
        if params.opacity is not None
        else (DEFAULT_PROTEIN_SURF_OPACITY if is_protein_surf else effective_surface_opacity(cfg))
    )
    ms = build_molecular_surface(
        sa.positions,
        sa.radii,
        color=params.color,
        probe_radius=params.probe,
        surface_style=cfg.surface_style,
        surface_bands=cfg.surface_bands,
        surface_gradient_strength=cfg.surface_gradient_strength,
        opacity=min(1.0, eff_op),
        grid_res=150 if fixed_bounds is None else 120,
        fixed_bounds=eff_bounds,
        atom_scalars=sa.scalars,
        atom_groups=sa.atom_groups,
        group_colors=sa.group_colors,
        palette=sa.palette,
        scalar_range=sa.scalar_range,
        outline_width=params.outline_width,
        outline_color=resolve_color(params.outline_color) if params.outline_color else "",
        layer=params.layer or ("back" if is_protein_surf else DEFAULT_SURF_LAYER),
    )
    state.mol_surfaces.append(ms)


def compute_void_surface(
    graph: nx.Graph,
    cfg: RenderConfig,
    params: VoidParams,
    *,
    state: SceneState,
    cache: SurfaceCache | None = None,
    pose: RigidTransform | None = None,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    prime_only: bool = False,
) -> None:
    """Build or project a 3D rolling-ball enclosed void surface (``--void``) onto ``state.mol_surfaces``."""
    from xyzrender.mol_surface import compute_cavity_volume, project_cavity_surface

    if cache is not None and cache.cavity_vol_computed:
        vol = cache.cavity_vol
    else:
        if state.protein_data is not None and params.include_polymer:
            sa = protein_surf_arrays(cfg, state, mode=None, cache=cache, graph=graph, extra_indices=params.indices)
            pos, rad = sa.positions, sa.radii
        else:
            _, pos, rad = surface_atom_arrays(graph, params.indices)
        # Store the cached cavity volume in source space so project_cavity_surface(vol, pose) never double-rotates.
        if pose is not None and len(pos) > 0:
            pos = pose.inverse().points(pos)
        vol = compute_cavity_volume(
            pos,
            rad,
            probe_radius=params.probe,
            probe_out=params.probe_out,
            trim=params.trim,
            min_volume=params.min_volume,
            grid_n=params.grid_n,
        )
        if cache is not None:
            cache.cavity_vol = vol
            cache.cavity_vol_computed = True
        if vol is None:
            logger.warning("No enclosed internal cavity found for --void")
    if prime_only or vol is None:
        return
    from xyzrender.colors import resolve_color
    from xyzrender.config import effective_surface_opacity

    eff_op = params.opacity if params.opacity is not None else effective_surface_opacity(cfg)
    ms = project_cavity_surface(
        vol,
        rot=pose.rotation if pose is not None else None,
        source_center=pose.source_center if pose is not None else None,
        target_center=pose.target_center if pose is not None else None,
        color=params.color,
        surface_style=cfg.surface_style,
        surface_bands=cfg.surface_bands,
        surface_gradient_strength=cfg.surface_gradient_strength,
        opacity=min(1.0, eff_op),
        grid_res=145 if fixed_bounds is None else 115,
        fixed_bounds=fixed_bounds,
        outline_width=params.outline_width,
        outline_color=resolve_color(params.outline_color) if params.outline_color else "",
        cache=cache,
    )
    state.mol_surfaces.append(ms)


def bind_surface(
    mol: Molecule,
    cube: CubeData | None,
    params: MOParams | DensParams | ESPParams | NCIParams | SurfParams | VoidParams,
    *,
    pose: RigidTransform | None = None,
    aux_cube: CubeData | None = None,
    iso_was_explicit: bool = False,
) -> BoundSurface:
    """Bind once before static projection or rigid motion.

    Only the graph-only compatibility adapter supplies an external registration;
    API models resolve attachment through their retained physical source.
    """
    if isinstance(params, (SurfParams, VoidParams)):
        from xyzrender.utils import RigidTransform

        resolved_pose = pose if pose is not None else RigidTransform(np.eye(3), np.zeros(3), np.zeros(3))
        return BoundSurface(None, params, resolved_pose)
    if cube is None:
        if isinstance(params, ESPParams):
            raise ValueError("esp= requires a density .cube or .cub file loaded via load()")
        if isinstance(params, NCIParams):
            raise ValueError("nci_surf= requires a density .cube or .cub file loaded via load()")
        mode = "mo" if isinstance(params, MOParams) else "dens"
        raise ValueError(f"{mode}=True requires a .cube or .cub file loaded via load()")
    resolved_pose = pose if pose is not None else mol._surface_pose(cube)
    return BoundSurface(cube, params, resolved_pose, aux_cube=aux_cube, iso_was_explicit=iso_was_explicit)


def recompute_surface(
    surface: BoundSurface,
    graph: nx.Graph,
    cfg: RenderConfig,
    cache: SurfaceCache,
    *,
    state: SceneState,
    prime_only: bool = False,
    legend: ScalarLegend | None = None,
) -> None:
    """Project a bound frame using its run-owned cache and mandatory known pose.

    When *prime_only* is ``True``, only rotation-invariant cache entries (3D lobes,
    halo buffers, 3D cavity volume, 3D isosurface ESP range, bounding sphere radius)
    are populated — zero throwaway frame-0 2D ray-casting is performed.
    """
    if isinstance(surface.params, SurfParams):
        if cache.surf_atoms is None:
            sa = _surf_atom_arrays_and_scalars(graph, cfg, surface.params, state=state, cache=cache, legend=legend)
            cache.surf_atoms = (sa.positions, sa.radii)
        if not prime_only:
            compute_surf_surface(
                graph, cfg, surface.params, state=state, cache=cache, fixed_bounds=cache.fixed_bounds, legend=legend
            )
        return
    if isinstance(surface.params, VoidParams):
        compute_void_surface(
            graph,
            cfg,
            surface.params,
            state=state,
            cache=cache,
            pose=surface.pose,
            fixed_bounds=cache.fixed_bounds,
            prime_only=prime_only,
        )
        return
    from xyzrender.cube_surfaces import prime_cube_surface, project_cube_surface

    if prime_only:
        prime_cube_surface(graph, cfg, surface, cache)
    else:
        project_cube_surface(graph, cfg, surface, state=state, cache=cache)


def _square_bounds(pivot: np.ndarray, r: float) -> tuple[float, float, float, float]:
    return (float(pivot[0] - r), float(pivot[0] + r), float(pivot[1] - r), float(pivot[1] + r))


def prime_surface_rotation_bounds(
    surfaces: Sequence[BoundSurface],
    pivot: np.ndarray,
    caches: Sequence[SurfaceCache],
    *,
    clip_radius: float | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute full-rotation source-volume envelope and seed tight fixed bounds on all surface caches."""
    from xyzrender.contours import voxel_positions_ang
    from xyzrender.cube import prepare_cube
    from xyzrender.mol_surface import effective_surf_radii

    radius = 0.0
    for surface, cache in zip(surfaces, caches, strict=True):
        if isinstance(surface.params, (VoidParams, SurfParams)):
            r_geom = 0.0
            if isinstance(surface.params, VoidParams):
                vol = cache.cavity_vol
                if vol is not None and len(vol.voxels_3d) > 0:
                    vox_world = surface.pose.points(vol.voxels_3d)
                    r_geom = float(np.linalg.norm(vox_world - pivot, axis=1).max()) + max(1.0, 2.0 * vol.spacing)
            else:
                surf_atoms = cache.surf_atoms
                if surf_atoms is not None and len(surf_atoms[0]) > 0:
                    s_pos, s_rad = surf_atoms
                    eff_r = effective_surf_radii(s_rad, surface.params.probe)
                    r_geom = float((np.linalg.norm(s_pos - pivot, axis=1) + eff_r).max()) + 1.2
                    if clip_radius is not None and surface.params.include_polymer:
                        r_geom = min(r_geom, clip_radius)
            if r_geom > 0.0:
                radius = max(radius, r_geom)
                cache.fixed_bounds = _square_bounds(pivot, r_geom)
            continue

        # Unified active-voxel rotating sphere for all 4 cube surface routes (MO, Dens, ESP, NCI).
        active: np.ndarray | None = None
        is_nci = isinstance(surface.params, NCIParams)
        pos_list = cache.nci_lobe_pos if is_nci else cache.mo_lobe_pos
        if pos_list is not None:
            active = np.vstack(pos_list) if pos_list else None
        elif not is_nci and surface.cube is not None:
            is_mo = isinstance(surface.params, MOParams)
            cube_r = prepare_cube(
                surface.cube, surface.params.isovalue, bipolar=is_mo, cache=cache, cache_key="primary"
            )
            values = np.abs(cube_r.grid_data) if is_mo else cube_r.grid_data
            active_idx = np.flatnonzero(values.ravel() >= surface.params.isovalue)
            if active_idx.size:
                active = voxel_positions_ang(cube_r, active_idx)
        if active is None or active.size == 0:
            continue
        source_pivot = surface.pose.inverse().points(pivot)
        r_raw = float(np.linalg.norm(active - source_pivot, axis=1).max())
        radius = max(radius, r_raw * (1.08 if is_nci else 1.05) + (0.5 if is_nci else 0.0))
        cache.fixed_bounds = _square_bounds(pivot, r_raw * 1.08 + (0.5 if is_nci else 0.35))
    return (pivot[:2] - radius, pivot[:2] + radius) if radius else None


def _prepare_surface_view(mol: Molecule, cfg: RenderConfig, *, tilt_degrees: float | None = None) -> None:
    """Resolve standalone surface defaults before shared view preparation."""
    from xyzrender.align import SURFACE_VIEW, prepare_view

    if mol.oriented:
        cfg.auto_orient = False
    prepare_view(mol, cfg, SURFACE_VIEW, tilt_degrees=tilt_degrees)


def compute_mo_surface(
    mol: Molecule,
    cube: CubeData,
    cfg: RenderConfig,
    params: MOParams,
    *,
    state: SceneState | None = None,
) -> SurfaceContours:
    """Build MO contours, storing on *state* if provided, and return them."""
    from xyzrender.cube_surfaces import project_cube_surface
    from xyzrender.types import SceneState

    target = state if state is not None else SceneState()
    _prepare_surface_view(mol, cfg, tilt_degrees=-30.0)
    project_cube_surface(mol.graph, cfg, bind_surface(mol, cube, params), state=target)
    assert target.mo_contours is not None
    return target.mo_contours


def compute_dens_surface(
    mol: Molecule,
    cube: CubeData,
    cfg: RenderConfig,
    params: DensParams,
    *,
    state: SceneState | None = None,
) -> SurfaceContours:
    """Build density contours, storing on *state* if provided, and return them."""
    from xyzrender.cube_surfaces import project_cube_surface
    from xyzrender.types import SceneState

    target = state if state is not None else SceneState()
    _prepare_surface_view(mol, cfg)
    project_cube_surface(mol.graph, cfg, bind_surface(mol, cube, params), state=target)
    assert target.dens_contours is not None
    return target.dens_contours


def compute_esp_surface(
    mol: Molecule,
    dens_cube: CubeData,
    esp_cube: CubeData,
    cfg: RenderConfig,
    params: ESPParams,
    *,
    state: SceneState | None = None,
) -> ESPSurface:
    """Build an ESP surface, storing on *state* if provided, and return it."""
    from xyzrender.cube_surfaces import project_cube_surface
    from xyzrender.types import SceneState

    target = state if state is not None else SceneState()
    _prepare_surface_view(mol, cfg)
    project_cube_surface(mol.graph, cfg, bind_surface(mol, dens_cube, params, aux_cube=esp_cube), state=target)
    assert target.esp_surface is not None
    return target.esp_surface


def compute_nci_surface(
    mol: Molecule,
    dens_cube: CubeData,
    grad_cube: CubeData,
    cfg: RenderConfig,
    params: NCIParams,
    *,
    state: SceneState | None = None,
    surface_mode: str = "auto",
    iso_was_explicit: bool = False,
) -> NCIContours:
    """Build NCI contours, storing on *state* if provided, and return them."""
    from xyzrender.cube_surfaces import project_cube_surface
    from xyzrender.types import SceneState

    target = state if state is not None else SceneState()
    _prepare_surface_view(mol, cfg)
    project_cube_surface(
        mol.graph,
        cfg,
        bind_surface(mol, dens_cube, params, aux_cube=grad_cube, iso_was_explicit=iso_was_explicit),
        state=target,
        surface_mode=surface_mode,
    )
    assert target.nci_contours is not None
    return target.nci_contours
