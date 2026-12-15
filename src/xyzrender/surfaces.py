"""Library-callable surface builders.

Each ``compute_*_surface()`` function handles the full surface pipeline:

1. Apply PCA auto-orientation (if ``cfg.auto_orient`` is set) and resolve
   the volume pose through the molecule-owned source binding.
2. Build the 2-D surface contours / raster.
3. Store the result on *cfg* (mutates in-place).

These are the entry points for programmatic use (notebooks, scripts).
The high-level API prepares the view before calling the internal contour
consumers; these public entry points retain standalone view preparation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from xyzrender.types import ESPParams, MOParams, NCIParams, SurfParams, VoidParams

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence

    import networkx as nx

    from xyzrender.config import SurfaceOverrides
    from xyzrender.cube import CubeData
    from xyzrender.types import DensParams, Molecule, RenderConfig, ScalarLegend
    from xyzrender.utils import RigidTransform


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
    if spec is False:
        return ()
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
        bad = sorted(n for n in raw_nodes if n not in graph)
        if bad:
            msg = f"{what}: atom {bad[0] + 1} is out of range or was excluded from the render"
            raise ValueError(msg)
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


def load_esp_cube(cfg: RenderConfig, dens_cube: CubeData | None, esp: str | os.PathLike | CubeData) -> CubeData:
    """Validate ESP prerequisites and parse (or accept in-memory) the auxiliary potential cube."""
    if dens_cube is None:
        msg = "esp= requires a density .cube or .cub file loaded via load()"
        raise ValueError(msg)
    if cfg.cmap_range is not None and cfg.cmap_symm:
        msg = "--cmap-range and --cmap-symm are mutually exclusive"
        raise ValueError(msg)
    return _load_cube_input(None, esp, what="esp")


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
    nci: str | os.PathLike | CubeData | None = None,
) -> BoundSurface | None:
    """Resolve generic ``cube``/``cube_map`` or a chemistry wrapper into one ``BoundSurface``.

    Generic ``cube`` / ``cube_map`` forms the base layer; ``dens``, ``esp``, ``mo``,
    and ``nci`` are thin chemistry-default wrappers over the same bound-surface
    primitives (shared by both static ``render()`` and rotating ``render_gif()``).
    """
    from xyzrender.colors import DEFAULT_CMAP_PALETTE, DEFAULT_ESP_PALETTE
    from xyzrender.config import build_surface_params, normalize_cube_color
    from xyzrender.cube import _binary_level_bounds
    from xyzrender.types import DensParams

    has_cube = (cube is not None and cube is not False) or cube_map is not None
    if has_cube:
        cols = normalize_cube_color(overrides.cube_color)
        surf_cube = _load_cube_input(mol.cube_data, True if (cube is None or cube is False) else cube, what="cube")
        bin_bounds = _binary_level_bounds(surf_cube.grid_data)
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
            return bind_surface(mol, surf_cube, cfg, params, aux_cube=prop_cube)

        if cols is not None and len(cols) == 2:
            iso = overrides.iso if overrides.iso is not None else cfg.mo_isovalue
            return bind_surface(mol, surf_cube, cfg, MOParams(isovalue=iso, pos_color=cols[0], neg_color=cols[1]))

        iso = overrides.iso if overrides.iso is not None else default_iso
        color = cols[0] if cols is not None else cfg.dens_color
        return bind_surface(mol, surf_cube, cfg, DensParams(isovalue=iso, color=color))

    has_mo = bool(mo)
    has_dens = bool(dens)
    has_esp = esp is not None
    has_nci = nci is not None
    if not (has_mo or has_dens or has_esp or has_nci):
        return None

    cube_data = mol.cube_data
    if has_esp and cube_data is None:
        raise ValueError("esp= requires a density .cube or .cub file loaded via load()")
    if has_nci and cube_data is None:
        raise ValueError("nci= requires a density .cube or .cub file loaded via load()")

    mo_p, dens_p, esp_p, nci_p = build_surface_params(
        cfg,
        overrides,
        has_mo=has_mo,
        has_dens=has_dens,
        has_esp=has_esp,
        has_nci=has_nci,
    )
    if mo_p is not None:
        return bind_surface(mol, cube_data, cfg, mo_p)
    if dens_p is not None:
        return bind_surface(mol, cube_data, cfg, dens_p)
    if esp_p is not None and esp is not None:
        esp_cube = load_esp_cube(cfg, cube_data, esp)
        esp_p.palette = cfg.cmap_palette or DEFAULT_ESP_PALETTE
        return bind_surface(mol, cube_data, cfg, esp_p, aux_cube=esp_cube)
    if nci_p is not None and nci is not None:
        nci_cube = _load_cube_input(None, nci, what="nci")
        return bind_surface(mol, cube_data, cfg, nci_p, aux_cube=nci_cube, iso_was_explicit=overrides.iso is not None)
    return None


def compute_bound_cube_surface(surface: BoundSurface, mol: Molecule, cfg: RenderConfig) -> None:
    """Compute a static cube surface from a resolved :class:`BoundSurface` onto *cfg*."""
    assert surface.cube is not None
    if isinstance(surface.params, MOParams):
        _compute_mo_surface(mol, surface.cube, cfg, surface.params)
    elif isinstance(surface.params, ESPParams):
        assert surface.aux_cube is not None
        _compute_esp_surface(mol, surface.cube, surface.aux_cube, cfg, surface.params)
    elif isinstance(surface.params, NCIParams):
        assert surface.aux_cube is not None
        _compute_nci_surface(
            mol, surface.cube, surface.aux_cube, cfg, surface.params, iso_was_explicit=surface.iso_was_explicit
        )
    else:
        from xyzrender.types import DensParams

        assert isinstance(surface.params, DensParams)
        _compute_dens_surface(mol, surface.cube, cfg, surface.params)


def build_mol_surface_params(
    cfg: RenderConfig,
    graph: nx.Graph,
    *,
    surf: bool | str | list[int] | None = None,
    void: bool | str | list[int] | VoidParams | None = None,
    has_cube: bool = False,
) -> tuple[SurfParams | None, VoidParams | None]:
    """Construct validated :class:`SurfParams` and :class:`VoidParams` from config + selectors."""
    from dataclasses import replace

    from xyzrender.colors import resolve_color
    from xyzrender.types import _DEFAULT_SURF_LAYER, _DEFAULT_SURFACE_OPACITY

    s_params: SurfParams | None = None
    v_params: VoidParams | None = None
    has_void_surf = void is not None and void is not False
    if surf is not None and surf is not False:
        if cfg.surf_opacity is not None:
            s_op: float | None = cfg.surf_opacity
        elif not has_cube and not has_void_surf and cfg.surface_opacity is not None:
            s_op = cfg.surface_opacity
        else:
            s_op = _DEFAULT_SURFACE_OPACITY
        s_params = SurfParams(
            indices=resolve_surface_nodes(surf, graph, what="surf"),
            color=cfg.surf_color,
            probe=cfg.surf_probe,
            layer=cfg.surf_layer or _DEFAULT_SURF_LAYER,
            opacity=s_op,
        )
    if isinstance(void, VoidParams):
        v_op = (
            void.opacity
            if void.opacity is not None
            else (
                cfg.void_opacity
                if cfg.void_opacity is not None
                else (
                    cfg.surface_opacity
                    if (not has_cube and cfg.surface_opacity is not None)
                    else _DEFAULT_SURFACE_OPACITY
                )
            )
        )
        v_params = replace(void, color=resolve_color(void.color), opacity=v_op)
    elif has_void_surf:
        v_op = (
            cfg.void_opacity
            if cfg.void_opacity is not None
            else (
                cfg.surface_opacity if (not has_cube and cfg.surface_opacity is not None) else _DEFAULT_SURFACE_OPACITY
            )
        )
        v_params = VoidParams(
            indices=resolve_surface_nodes(void, graph, what="void"),
            color=cfg.void_color,
            probe=cfg.void_probe,
            opacity=v_op,
        )
    return s_params, v_params


def _surface_atom_arrays(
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
    """Resolve per-atom scalar values (preserving ``_STYLE_SOURCE`` for replicas)."""
    from xyzrender.cmap import cmap_value_range
    from xyzrender.types import _STYLE_SOURCE

    if not cfg.atom_cmap or not nodes:
        return None, cfg.cmap_range
    vals = [cfg.atom_cmap.get(graph.nodes[n].get(_STYLE_SOURCE, n)) for n in nodes]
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


def _compute_surf_surface(
    graph: nx.Graph,
    cfg: RenderConfig,
    params: SurfParams,
    *,
    cache: dict | None = None,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    legend: ScalarLegend | None = None,
) -> None:
    """Build a smooth external molecular surface (``--surf``) and append to ``cfg.mol_surfaces``."""
    from xyzrender.colors import DEFAULT_CMAP_PALETTE, resolve_color
    from xyzrender.config import effective_surface_opacity
    from xyzrender.mol_surface import build_molecular_surface
    from xyzrender.types import _DEFAULT_SURF_LAYER

    nodes, pos, rad = _surface_atom_arrays(graph, params.indices)
    if len(nodes) == 0:
        return
    if cache is not None and "surf_scalars" in cache:
        scalars, scalar_range = cache["surf_scalars"]
    else:
        scalars, scalar_range = _resolve_surf_scalars(graph, nodes, cfg, legend=legend)
    eff_op = params.opacity if params.opacity is not None else effective_surface_opacity(cfg)
    ms = build_molecular_surface(
        pos,
        rad,
        color=params.color,
        probe_radius=params.probe,
        surface_style=cfg.surface_style,
        surface_bands=cfg.surface_bands,
        surface_gradient_strength=cfg.surface_gradient_strength,
        opacity=min(1.0, eff_op),
        grid_res=150 if fixed_bounds is None else 120,
        fixed_bounds=fixed_bounds,
        atom_scalars=scalars,
        palette=cfg.cmap_palette or DEFAULT_CMAP_PALETTE,
        scalar_range=scalar_range,
        outline_width=params.outline_width,
        outline_color=resolve_color(params.outline_color) if params.outline_color else "",
        layer=params.layer or _DEFAULT_SURF_LAYER,
    )
    cfg.mol_surfaces.append(ms)


def _compute_void_surface(
    graph: nx.Graph,
    cfg: RenderConfig,
    params: VoidParams,
    *,
    cache: dict | None = None,
    pose: RigidTransform | None = None,
    fixed_bounds: tuple[float, float, float, float] | None = None,
    prime_only: bool = False,
) -> None:
    """Build or project a 3D rolling-ball enclosed void surface (``--void``) onto ``cfg.mol_surfaces``."""
    from xyzrender.mol_surface import compute_cavity_volume, project_cavity_surface

    if cache is not None and "cavity_vol" in cache:
        vol = cache["cavity_vol"]
    else:
        _, pos, rad = _surface_atom_arrays(graph, params.indices)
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
            cache["cavity_vol"] = vol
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
    )
    cfg.mol_surfaces.append(ms)


def bind_surface(
    mol: Molecule,
    cube: CubeData | None,
    cfg: RenderConfig,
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
            raise ValueError("nci= requires a density .cube or .cub file loaded via load()")
        mode = "mo" if isinstance(params, MOParams) else "dens"
        raise ValueError(f"{mode}=True requires a .cube or .cub file loaded via load()")
    resolved_pose = pose if pose is not None else mol._surface_pose(cube)
    return BoundSurface(cube, params, resolved_pose, aux_cube=aux_cube, iso_was_explicit=iso_was_explicit)


def recompute_surface(
    surface: BoundSurface,
    graph: nx.Graph,
    cfg: RenderConfig,
    cache: dict,
    *,
    prime_only: bool = False,
    legend: ScalarLegend | None = None,
) -> None:
    """Project a bound frame using its run-owned cache and mandatory known pose.

    When *prime_only* is ``True``, only rotation-invariant cache entries (3D lobes,
    halo buffers, 3D cavity volume, 3D isosurface ESP range, bounding sphere radius)
    are populated — zero throwaway frame-0 2D ray-casting is performed.
    """
    if isinstance(surface.params, SurfParams):
        if "surf_atoms" not in cache:
            nodes, pos, rad = _surface_atom_arrays(graph, surface.params.indices)
            cache["surf_atoms"] = (pos, rad)
            cache["surf_scalars"] = _resolve_surf_scalars(graph, nodes, cfg, legend=legend)
        if not prime_only:
            _compute_surf_surface(
                graph, cfg, surface.params, cache=cache, fixed_bounds=cache.get("fixed_bounds"), legend=legend
            )
        return
    if isinstance(surface.params, VoidParams):
        _compute_void_surface(
            graph,
            cfg,
            surface.params,
            cache=cache,
            pose=surface.pose,
            fixed_bounds=cache.get("fixed_bounds"),
            prime_only=prime_only,
        )
        return
    if surface.cube is None:
        raise ValueError("Volume surface recomputation requires a loaded cube")
    if prime_only:
        from xyzrender.contours import cube_frame_bounds

        if isinstance(surface.params, MOParams):
            from xyzrender.mo import prime_mo_cache

            prime_mo_cache(surface.cube, surface.params.isovalue, cache)
        elif isinstance(surface.params, ESPParams):
            from xyzrender.esp import prime_esp_cache

            if surface.aux_cube is None:
                raise ValueError("ESP surface requires an auxiliary potential cube")
            prime_esp_cache(surface.cube, surface.aux_cube, surface.params, cfg, cache)
        elif isinstance(surface.params, NCIParams):
            from xyzrender.nci import prime_nci_cache

            if surface.aux_cube is None:
                raise ValueError("NCI surface requires an auxiliary gradient/dg cube")
            prime_nci_cache(
                surface.cube,
                surface.aux_cube,
                surface.params,
                cache,
                iso_was_explicit=surface.iso_was_explicit,
            )
        else:
            from xyzrender.dens import prime_dens_cache

            prime_dens_cache(surface.cube, surface.params.isovalue, cfg.surface_style, cache)
        cube_frame_bounds(surface.cube, graph, cache, surface.pose)
        return
    from xyzrender.config import effective_surface_opacity

    if isinstance(surface.params, MOParams):
        from xyzrender.mo import recompute_mo

        recompute_mo(
            graph, cfg, surface.params, surface.cube, effective_surface_opacity(cfg), cache, _pose=surface.pose
        )
    elif isinstance(surface.params, ESPParams):
        from xyzrender.esp import recompute_esp

        if surface.aux_cube is None:
            raise ValueError("ESP surface requires an auxiliary potential cube")
        recompute_esp(
            graph,
            cfg,
            surface.params,
            surface.cube,
            surface.aux_cube,
            effective_surface_opacity(cfg),
            cache,
            _pose=surface.pose,
        )
    elif isinstance(surface.params, NCIParams):
        from xyzrender.nci import recompute_nci

        if surface.aux_cube is None:
            raise ValueError("NCI surface requires an auxiliary gradient/dg cube")
        recompute_nci(
            graph,
            cfg,
            surface.params,
            surface.cube,
            surface.aux_cube,
            effective_surface_opacity(cfg, default=cfg.nci_opacity),
            cache,
            iso_was_explicit=surface.iso_was_explicit,
            _pose=surface.pose,
        )
    else:
        from xyzrender.dens import recompute_dens

        recompute_dens(
            graph, cfg, surface.params, surface.cube, effective_surface_opacity(cfg), cache, _pose=surface.pose
        )


def _square_bounds(pivot: np.ndarray, r: float) -> tuple[float, float, float, float]:
    return (float(pivot[0] - r), float(pivot[0] + r), float(pivot[1] - r), float(pivot[1] + r))


def prime_surface_rotation_bounds(
    surfaces: Sequence[BoundSurface], pivot: np.ndarray, caches: Sequence[dict]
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
                vol = cache.get("cavity_vol")
                if vol is not None and len(vol.voxels_3d) > 0:
                    vox_world = surface.pose.points(vol.voxels_3d)
                    r_geom = float(np.linalg.norm(vox_world - pivot, axis=1).max()) + max(1.0, 2.0 * vol.spacing)
            else:
                surf_atoms = cache.get("surf_atoms")
                if surf_atoms is not None and len(surf_atoms[0]) > 0:
                    s_pos, s_rad = surf_atoms
                    eff_r = effective_surf_radii(s_rad, surface.params.probe)
                    r_geom = float((np.linalg.norm(s_pos - pivot, axis=1) + eff_r).max()) + 1.2
            if r_geom > 0.0:
                radius = max(radius, r_geom)
                cache["fixed_bounds"] = _square_bounds(pivot, r_geom)
            continue

        # Unified active-voxel rotating sphere for all 4 cube surface routes (MO, Dens, ESP, NCI).
        active: np.ndarray | None = None
        is_nci = isinstance(surface.params, NCIParams)
        pos_list = cache.get("nci_lobe_pos_list" if is_nci else "lobe_pos_list")
        if pos_list is not None:
            active = np.vstack(pos_list) if pos_list else None
        elif not is_nci and surface.cube is not None:
            is_mo = isinstance(surface.params, MOParams)
            cube_r = prepare_cube(surface.cube, surface.params.isovalue)
            values = np.abs(cube_r.grid_data) if is_mo else cube_r.grid_data
            active_idx = np.flatnonzero(values.ravel() >= surface.params.isovalue)
            if active_idx.size:
                active = voxel_positions_ang(cube_r, active_idx)
        if active is None or active.size == 0:
            continue
        source_pivot = surface.pose.inverse().points(pivot)
        r_raw = float(np.linalg.norm(active - source_pivot, axis=1).max())
        radius = max(radius, r_raw * (1.08 if is_nci else 1.05) + (0.5 if is_nci else 0.0))
        cache["fixed_bounds"] = _square_bounds(pivot, r_raw * 1.08 + (0.5 if is_nci else 0.35))
    return (pivot[:2] - radius, pivot[:2] + radius) if radius else None


def surface_rotation_bounds(
    surfaces: Sequence[BoundSurface], pivot: np.ndarray, caches: Sequence[dict]
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return full-rotation source-volume XY envelope without mutating caller caches."""
    return prime_surface_rotation_bounds(surfaces, pivot, [dict(c) for c in caches])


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
) -> None:
    """Build MO contours and store on ``cfg.mo_contours``.

    PCA-orients *mol* (if not already) with a ``-30`` degree x-axis tilt to
    separate above/below-plane orbital lobes. The volume consumes the retained
    source pose, including rotations that atom coordinates cannot reconstruct.

    Parameters
    ----------
    mol:
        Molecule.  Orientation is applied via :meth:`Molecule.orient` if
        ``cfg.auto_orient`` is set and the molecule is not already oriented.
    cube:
        Gaussian cube file containing the molecular orbital data.
    cfg:
        Render configuration.  ``mo_contours`` is updated in-place.
    params:
        MO surface parameters (isovalue, colors).
    """
    _prepare_surface_view(mol, cfg, tilt_degrees=-30.0)
    _compute_mo_surface(mol, cube, cfg, params)


def _compute_mo_surface(
    mol: Molecule,
    cube: CubeData | None,
    cfg: RenderConfig,
    params: MOParams,
) -> None:
    """Build surface data from an already-resolved model view."""
    from xyzrender.mo import build_mo_contours

    surface = bind_surface(mol, cube, cfg, params)
    assert surface.cube is not None
    pose = surface.pose
    cfg.mo_contours = build_mo_contours(
        surface.cube,
        params,
        rot=pose.rotation,
        atom_centroid=pose.source_center,
        target_centroid=pose.target_center,
        surface_style=cfg.surface_style,
        surface_bands=cfg.surface_bands,
        surface_gradient_strength=cfg.surface_gradient_strength,
    )


def compute_dens_surface(
    mol: Molecule,
    cube: CubeData,
    cfg: RenderConfig,
    params: DensParams,
) -> None:
    """Build density contours and store on ``cfg.dens_contours``.

    Parameters
    ----------
    mol:
        Molecule.  Orientation is applied via :meth:`Molecule.orient` if
        ``cfg.auto_orient`` is set.
    cube:
        Gaussian cube file containing the electron density data.
    cfg:
        Render configuration.  ``dens_contours`` is updated in-place.
    params:
        Density surface parameters (isovalue, color).
    """
    _prepare_surface_view(mol, cfg)
    _compute_dens_surface(mol, cube, cfg, params)


def _compute_dens_surface(
    mol: Molecule,
    cube: CubeData | None,
    cfg: RenderConfig,
    params: DensParams,
) -> None:
    """Build surface data from an already-resolved model view."""
    from xyzrender.colors import resolve_color
    from xyzrender.dens import build_density_contours

    surface = bind_surface(mol, cube, cfg, params)
    assert surface.cube is not None
    pose = surface.pose
    atom_pos = np.array(
        [d["position"] for _, d in mol.graph.nodes(data=True) if d.get("symbol") != "*" and not d.get("image")],
        dtype=float,
    )
    cfg.dens_contours = build_density_contours(
        surface.cube,
        isovalue=params.isovalue,
        color=resolve_color(params.color),
        rot=pose.rotation,
        atom_centroid=pose.source_center,
        target_centroid=pose.target_center,
        atom_pos=atom_pos if len(atom_pos) > 0 else None,
        surface_style=cfg.surface_style,
        surface_bands=cfg.surface_bands,
        surface_gradient_strength=cfg.surface_gradient_strength,
    )


def compute_esp_surface(
    mol: Molecule,
    dens_cube: CubeData,
    esp_cube: CubeData,
    cfg: RenderConfig,
    params: ESPParams,
) -> None:
    """Build an ESP surface and store on ``cfg.esp_surface``.

    Parameters
    ----------
    mol:
        Molecule.  Orientation is applied via :meth:`Molecule.orient` if
        ``cfg.auto_orient`` is set.
    dens_cube:
        Gaussian cube file containing the electron density (used for the
        isosurface and atom geometry).
    esp_cube:
        Gaussian cube file containing the electrostatic potential values
        mapped onto the density isosurface.
    cfg:
        Render configuration.  ``esp_surface`` is updated in-place.
    params:
        ESP surface parameters (isovalue of the density isosurface).
    """
    _prepare_surface_view(mol, cfg)
    _compute_esp_surface(mol, dens_cube, esp_cube, cfg, params)


def _compute_esp_surface(
    mol: Molecule,
    dens_cube: CubeData,
    esp_cube: CubeData,
    cfg: RenderConfig,
    params: ESPParams,
) -> None:
    """Build surface data from an already-resolved model view."""
    from xyzrender.colors import DEFAULT_ESP_PALETTE, fog_target
    from xyzrender.config import effective_surface_opacity
    from xyzrender.esp import build_esp_surface

    pose = mol._surface_pose(dens_cube)
    atom_pos = np.array(
        [d["position"] for _, d in mol.graph.nodes(data=True) if d.get("symbol") != "*" and not d.get("image")],
        dtype=float,
    )
    cfg.esp_surface = build_esp_surface(
        dens_cube,
        esp_cube,
        params,
        palette=cfg.cmap_palette or params.palette or DEFAULT_ESP_PALETTE,
        rot=pose.rotation,
        atom_centroid=pose.source_center,
        target_centroid=pose.target_center,
        atom_pos=atom_pos if len(atom_pos) > 0 else None,
        esp_range=cfg.cmap_range,
        esp_symm=cfg.cmap_symm,
        fog_strength=cfg.fog_strength if cfg.fog else 0.0,
        fog_col=fog_target(cfg.background, cfg.fog_color),
        surface_opacity=effective_surface_opacity(cfg),
        surface_style=cfg.surface_style,
        surface_bands=cfg.surface_bands,
        surface_gradient_strength=cfg.surface_gradient_strength,
    )


def compute_nci_surface(
    mol: Molecule,
    dens_cube: CubeData,
    grad_cube: CubeData,
    cfg: RenderConfig,
    params: NCIParams,
    *,
    surface_mode: str = "auto",
    iso_was_explicit: bool = False,
) -> None:
    """Build NCI contours and store on ``cfg.nci_contours``.

    Parameters
    ----------
    mol:
        Molecule.  Orientation is applied via :meth:`Molecule.orient` if
        ``cfg.auto_orient`` is set.
    dens_cube:
        Gaussian cube file containing the electron density (sign(lambda2)*rho
        values for NCI coloring, and atom geometry).
    grad_cube:
        Gaussian cube file containing the reduced density gradient (RDG)
        values used to locate NCI interaction regions.
    cfg:
        Render configuration.  ``nci_contours`` is updated in-place.
    params:
        NCI surface parameters (isovalue, color, color_mode, dens_cutoff).
    surface_mode:
        Surface interpretation mode: ``auto``, ``low_field``, or ``high_field``.
    iso_was_explicit:
        Whether the isovalue came from an explicit user override.
    """
    _prepare_surface_view(mol, cfg)
    _compute_nci_surface(
        mol, dens_cube, grad_cube, cfg, params, surface_mode=surface_mode, iso_was_explicit=iso_was_explicit
    )


def _compute_nci_surface(
    mol: Molecule,
    dens_cube: CubeData,
    grad_cube: CubeData,
    cfg: RenderConfig,
    params: NCIParams,
    *,
    surface_mode: str = "auto",
    iso_was_explicit: bool = False,
) -> None:
    """Build surface data from an already-resolved model view."""
    from xyzrender.nci import build_nci_contours

    pose = mol._surface_pose(dens_cube)
    cfg.nci_contours = build_nci_contours(
        grad_cube,
        dens_cube,
        params,
        rot=pose.rotation,
        atom_centroid=pose.source_center,
        target_centroid=pose.target_center,
        surface_style=cfg.surface_style,
        surface_bands=cfg.surface_bands,
        surface_gradient_strength=cfg.surface_gradient_strength,
        surface_mode=surface_mode,
        iso_was_explicit=iso_was_explicit,
    )
