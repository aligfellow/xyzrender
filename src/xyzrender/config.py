"""Configuration loading and validation for xyzrender."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from copy import copy, deepcopy
from dataclasses import dataclass, fields, replace
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from xyzrender.colors import resolve_color
from xyzrender.selectors import normalize_bond_specs
from xyzrender.types import (
    DEFAULT_PROTEIN_OUTLINE_COLOR,
    DEFAULT_SURFACE_OPACITY,
    DensParams,
    ESPParams,
    MOParams,
    NCIParams,
    OverlayConfig,
    RenderConfig,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any


@dataclass(frozen=True)
class SurfaceOverrides:
    """Per-render surface override values from ``render()``/``render_gif()`` kwargs.

    Constructed once at the public-API boundary and passed through internal
    surface-pipeline calls as a single object — replaces a kwargs-dict hop.
    Non-``None`` fields supersede preset defaults on ``cfg`` inside
    :func:`build_surface_params` and :func:`~xyzrender.surfaces.resolve_cube_surface`.

    ``cube_color`` accepts 1 colour (single-sign ``--cube``/``--dens``/uniform ``--nci-surf``)
    or 2 colours (bipolar ``±iso`` for ``--cube``/``--mo``). ``nci_mode`` accepts
    ``'mapped'`` (default), ``'avg'``, ``'uniform'``, or a colour name/hex.
    """

    iso: float | None = None
    cube_color: str | Sequence[str] | None = None
    nci_mode: str | None = None
    nci_cutoff: float | None = None


def effective_surface_opacity(cfg: RenderConfig, *, default: float = DEFAULT_SURFACE_OPACITY) -> float:
    """Resolve effective surface/cube opacity (explicit ``cfg.surface_opacity`` or *default*)."""
    return float(cfg.surface_opacity) if cfg.surface_opacity is not None else float(default)


def normalize_cube_color(cube_color: str | Sequence[str] | None) -> tuple[str, ...] | None:
    """Normalize ``cube_color`` to 1 colour (single-sign) or 2 colours (bipolar ±iso).

    Accepts a single string (including comma-separated ``"teal,coral"``) or a
    1-/2-element sequence. Rejects continuous colormap palette names with a
    direct message pointing to ``--cmap-palette``.
    """
    if cube_color is None:
        return None
    from xyzrender.colors import PALETTES

    raw_items = [cube_color] if isinstance(cube_color, str) else list(cube_color)
    tokens: list[str] = []
    for item in raw_items:
        for part in str(item).split(","):
            s = part.strip()
            if s:
                tokens.append(s)
    if not tokens:
        return None
    for tok in tokens:
        if tok.lower() in PALETTES:
            msg = f"{tok!r} is a colormap palette; use --cmap-palette for --esp / --cube-map"
            raise ValueError(msg)
    if len(tokens) not in (1, 2):
        msg = f"cube_color takes 1 color (single-sign) or 2 colors (bipolar ±iso), got {len(tokens)}"
        raise ValueError(msg)
    return tuple(tokens)


logger = logging.getLogger(__name__)

_PRESET_DIR = Path(__file__).parent / "presets"
_DEFAULT_CONFIG: dict | None = None
_FIELD_ALIASES = (
    ("mo_iso", "mo_isovalue"),
    ("dens_iso", "dens_isovalue"),
    ("nci_iso", "nci_isovalue"),
)
_RENDER_CONFIG_FIELDS = frozenset(f.name for f in fields(RenderConfig))
VALID_NCI_MODES = ("mapped", "avg", "uniform")


def _resolve_nci_mode_color(mode: str) -> str:
    """Resolve an explicit colour passed to ``nci_mode``, raising a clear error on unknown mode names."""
    try:
        return resolve_color(mode)
    except ValueError:
        msg = f"Unknown nci_mode: {mode!r} (expected {', '.join(repr(m) for m in VALID_NCI_MODES)}, or a valid color)"
        raise ValueError(msg) from None


def _load_default() -> dict:
    """Return the built-in default preset."""
    global _DEFAULT_CONFIG  # noqa: PLW0603
    if _DEFAULT_CONFIG is None:
        _DEFAULT_CONFIG = json.loads((_PRESET_DIR / "default.json").read_text())
    # Always return a deep copy so nested mappings (e.g. "colors") cannot
    # leak mutations between preset loads.
    return deepcopy(_DEFAULT_CONFIG)


def preset_names() -> tuple[str, ...]:
    """Return sorted built-in preset names."""
    return tuple(sorted(p.stem for p in _PRESET_DIR.glob("*.json") if p.stem != "named_colors"))


def _merge_onto_default(overrides: dict) -> dict:
    """Merge *overrides* on top of default.json, deep-merging nested dicts."""
    base = _load_default()
    # Normalize "colors" → "color_overrides" on both sides before deep-merging so
    # {"color_overrides": {"N": ...}} inherits default.json's "C" override.
    if "colors" in base:
        base["color_overrides"] = {**(base.pop("colors") or {}), **(base.get("color_overrides") or {})}
    if "colors" in overrides:
        overrides = dict(overrides)
        overrides["color_overrides"] = {**(overrides.pop("colors") or {}), **(overrides.get("color_overrides") or {})}
    # A supplied field must replace its default regardless of alias spelling.
    for old, new in (
        *_FIELD_ALIASES,
        ("regions", "region_specs"),
        ("highlight_color", "highlight_colors"),
    ):
        if old in overrides or new in overrides:
            base.pop(new if old in overrides else old, None)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k].update(v)
        else:
            base[k] = v
    return base


def load_config(name_or_path: str | Mapping[str, Any], *, merge_defaults: bool = True) -> dict:
    """Own a preset definition from a name, JSON file or mapping.

    All presets (including named built-ins like ``"flat"`` or ``"paton"``) are
    merged on top of ``default.json`` so unspecified keys always inherit the
    standard defaults. ``merge_defaults=False`` returns only the owned preset
    definition, so API context defaults can be applied below explicit values.
    The raw ``"default"`` definition is empty.
    """
    if isinstance(name_or_path, Mapping):
        definition = deepcopy(dict(name_or_path))
        return _merge_onto_default(definition) if merge_defaults else definition
    # Built-in default — returned as-is (it IS the base)
    if name_or_path == "default":
        return _load_default() if merge_defaults else {}

    # Other built-in presets — merge on top of default
    preset_file = _PRESET_DIR / f"{name_or_path}.json"
    if preset_file.exists():
        logger.debug("Loading preset: %s (on top of default)", preset_file)
        definition = json.loads(preset_file.read_text())
        return _merge_onto_default(definition) if merge_defaults else definition

    # User-provided file path — same merge
    path = Path(name_or_path)
    if path.exists():
        logger.debug("Loading config file: %s (on top of default)", path)
        definition = json.loads(path.read_text())
        return _merge_onto_default(definition) if merge_defaults else definition

    available = ", ".join(preset_names())
    msg = f"Config not found: {name_or_path!r} (built-in presets: {available})"
    raise FileNotFoundError(msg)


_PASSTHROUGH_COLORS = frozenset({"atom"})  # literal markers the renderer handles specially


def _resolve_color_fields(kw: dict, fields: tuple[str, ...]) -> None:
    """Resolve each CSS-name / hex entry in *kw* for the given *fields* to a hex string.

    Used to normalise preset JSON colour values (``"teal"`` → ``"#008080"``)
    both for top-level :class:`RenderConfig` fields and for the nested
    :class:`OverlayConfig` block.  ``None`` values and passthrough literals
    (e.g. ``"atom"`` = use per-element CPK) are left untouched.
    """
    for key in fields:
        v = kw.get(key)
        if v is not None and v not in _PASSTHROUGH_COLORS:
            kw[key] = resolve_color(v)


def _coerce_dash(v) -> tuple[float, float] | None:
    """Coerce a dash spec to ``(length, gap)`` floats.

    Accepts ``"len,gap"``, ``(len, gap)``, ``[len, gap]``, or ``None``.
    Both numbers are unitless multipliers of ``bond_width``.
    """
    if v is None:
        return None
    if isinstance(v, str):
        parts = v.split(",")
        if len(parts) != 2:
            raise ValueError(f"dash spec must be 'length,gap' (e.g. '1.2,2.2'), got {v!r}")
        try:
            return (float(parts[0]), float(parts[1]))
        except ValueError as e:
            raise ValueError(f"dash spec components must be numeric, got {v!r}") from e
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return (float(v[0]), float(v[1]))
    raise ValueError(f"dash spec must be 'length,gap' string or (length, gap) tuple, got {v!r}")


def validate_gradient(cfg: RenderConfig) -> None:
    """Validate gradient settings at configuration input boundaries."""
    if not isinstance(cfg.gradient, bool) and cfg.gradient not in ("smooth", "bands"):
        raise ValueError('gradient must be False, True, "smooth", or "bands"')
    if isinstance(cfg.gradient_bands, bool) or not isinstance(cfg.gradient_bands, int) or cfg.gradient_bands < 2:
        raise ValueError("gradient_bands must be an integer of at least 2")


def _render_config_fields(config_data: dict) -> dict:
    """Normalize one incoming layer without reinterpreting an admitted config."""
    merged = dict(config_data)

    # style_regions can't be deserialised from plain JSON dicts
    merged.pop("style_regions", None)

    # Extract preset-defined regions before RenderConfig (resolved at render time)
    region_specs = merged.pop("regions", None)
    if region_specs is not None:
        merged["region_specs"] = region_specs

    # "colors" key in JSON maps to color_overrides on RenderConfig; resolve named colors for both
    colors = merged.pop("colors", None)
    overrides = merged.get("color_overrides")
    if colors or overrides:
        combined_colors = {**(colors or {}), **(overrides or {})}
        merged["color_overrides"] = {sym: resolve_color(c) for sym, c in combined_colors.items()}

    # Rename JSON keys → RenderConfig field names
    for old, new in _FIELD_ALIASES:
        if old in merged:
            merged.setdefault(new, merged.pop(old))

    for key in ("ts_bonds", "nci_bonds"):
        if key in merged and merged[key] is not None:
            merged[key] = list(merged[key])
    for key in ("unbond", "bond"):
        if key in merged and merged[key] is not None:
            merged[key] = normalize_bond_specs(merged[key])

    # Normalise dash specs: JSON arrays / CLI strings → (float, float) tuple
    for k in ("ts_dash", "nci_dash"):
        if k in merged:
            merged[k] = _coerce_dash(merged[k])

    # Resolve all color fields to hex
    _color_fields = (
        "background",
        "fog_color",
        "bond_color",
        "bond_outline_color",
        "vdw_outline_color",
        "surface_outline_color",
        "protein_outline_color",
        "ts_color",
        "nci_color",
        "atom_stroke_color",
        "skeletal_label_color",
        "label_color",
        "cmap_unlabeled",
        "cell_color",
        "mo_pos_color",
        "mo_neg_color",
        "dens_color",
        "void_color",
        "pore_sphere_color",
        "mol_color",
        "vector_color",
    )
    _resolve_color_fields(merged, _color_fields)

    # Hydrate the preset JSON "overlay" block into an OverlayConfig instance.
    # Colour fields go through the same CSS-name → hex resolution as the top-level
    # fields above; a nested "config" sub-block is built through this same
    # preset machinery so any RenderConfig key is valid inside it.
    overlay_raw = merged.get("overlay")
    if overlay_raw is None:
        merged.pop("overlay", None)
    elif isinstance(overlay_raw, dict):
        overlay_kw: dict = dict(overlay_raw)
        _resolve_color_fields(overlay_kw, ("atom_stroke_color", "bond_color", "bond_outline_color"))
        if overlay_kw.get("color") is not None:
            overlay_kw["color"] = resolve_protein_color_spec(
                str(overlay_kw["color"]), field_name="overlay.color", allow_mode_list=True
            )
        ov_inner = overlay_kw.get("config")
        if isinstance(ov_inner, (str, Mapping)):
            overlay_kw["config"] = build_config(ov_inner)
        merged["overlay"] = OverlayConfig(**overlay_kw)

    # nci_mode can be a mode name ("mapped", "avg", "uniform") or a color — resolve if color
    if "nci_mode" in merged and merged["nci_mode"] not in (*VALID_NCI_MODES, None):
        merged["nci_mode"] = _resolve_nci_mode_color(merged["nci_mode"])

    # surf_color can be None (auto), a protein surface property mode ("hydrophobicity"), or a CSS colour
    if "surf_color" in merged and merged["surf_color"] is not None:
        merged["surf_color"] = _resolve_surf_color(merged["surf_color"])

    # axis_colors comes from JSON as a list of 3 strings; convert to tuple and resolve
    if "axis_colors" in merged:
        raw = merged["axis_colors"]
        merged["axis_colors"] = tuple(resolve_color(c) for c in raw)

    # protein_colors: optional list of colors (used for ss [H, E, C] or chain cycling)
    if "protein_colors" in merged and merged["protein_colors"] is not None:
        raw_pc = merged["protein_colors"]
        if isinstance(raw_pc, str):
            raw_pc = [c.strip() for c in raw_pc.split(",") if c.strip()]
        merged["protein_colors"] = [resolve_color(c) for c in raw_pc]

    # hull_colors: list of color strings (one per subset) → resolve to hex
    if "hull_colors" in merged and merged["hull_colors"] is not None:
        merged["hull_colors"] = [resolve_color(c) for c in merged["hull_colors"]]

    # highlight_colors: list of color strings → resolve to hex
    # Backward compat: old presets may have "highlight_color" (single string)
    if "highlight_color" in merged:
        old = merged.pop("highlight_color")
        merged.setdefault("highlight_colors", [resolve_color(old)])
    if "highlight_colors" in merged and merged["highlight_colors"] is not None:
        merged["highlight_colors"] = [resolve_color(c) for c in merged["highlight_colors"]]

    # radius_scale: JSON dict {"H": 0.8, ...} → list of (selector, factor) tuples
    if "radius_scale" in merged and isinstance(merged["radius_scale"], dict):
        merged["radius_scale"] = [(sel, factor) for sel, factor in merged["radius_scale"].items()]

    # Non-empty vdw_indices in a raw config enables VdW unless show_vdw is set explicitly.
    if "vdw_indices" in merged and "show_vdw" not in merged and merged["vdw_indices"] is not None:
        merged["show_vdw"] = bool(merged["vdw_indices"])

    return merged


def _resolve_surf_color(raw: object) -> str:
    """Resolve a ``surf_color`` token as a protein surface mode or CSS hex."""
    from xyzrender.protein import VALID_PROTEIN_SURF_MODES

    sc_raw = str(raw).strip()
    return sc_raw.lower() if sc_raw.lower() in VALID_PROTEIN_SURF_MODES else resolve_color(sc_raw)


_VALID_SURFACE_STYLES = ("banded", "smooth", "flat", "creased", "schematic", "mesh", "contour", "dot")


def validate_surface_config(cfg: RenderConfig) -> None:
    """Validate surface configuration fields on any :class:`RenderConfig` instance."""
    if cfg.surface_style not in _VALID_SURFACE_STYLES:
        msg = f"Invalid surface_style: {cfg.surface_style!r} (must be one of {', '.join(_VALID_SURFACE_STYLES)})"
        raise ValueError(msg)
    if cfg.surface_bands is not None and (
        isinstance(cfg.surface_bands, bool) or not isinstance(cfg.surface_bands, int) or cfg.surface_bands < 2
    ):
        raise ValueError("surface_bands must be an integer >= 2")
    for name, value in (
        ("surface_opacity", cfg.surface_opacity),
        ("surf_opacity", cfg.surf_opacity),
        ("void_opacity", cfg.void_opacity),
        ("nci_opacity", cfg.nci_opacity),
        ("surface_gradient_strength", cfg.surface_gradient_strength),
        ("surface_outline_width", cfg.surface_outline_width),
        ("surf_probe", cfg.surf_probe),
        ("glow_strength", cfg.glow_strength),
    ):
        if value is not None and (not isfinite(value) or value < 0):
            raise ValueError(f"{name} must be finite and >= 0")
    if cfg.surf_color is not None:
        cfg.surf_color = _resolve_surf_color(cfg.surf_color)
    if cfg.surf_layer is not None and cfg.surf_layer not in ("front", "back"):
        raise ValueError("surf_layer must be one of front, back")
    if cfg.void_probe is not None and (not isfinite(cfg.void_probe) or cfg.void_probe <= 0):
        raise ValueError("void_probe must be finite and > 0")


def _resolve_single_protein_color_token(token: str) -> str:
    """Resolve one color token as a protein color mode, continuous palette, or CSS hex."""
    from xyzrender.protein import VALID_PROTEIN_COLOR_MODES, resolve_protein_palette

    s = token.strip()
    if s.lower() in VALID_PROTEIN_COLOR_MODES:
        return s.lower()
    if (pal_name := resolve_protein_palette(s)) is not None:
        return pal_name
    return resolve_color(s)


def resolve_protein_color_spec(
    raw: str,
    *,
    field_name: str = "protein_color",
    allow_mode_list: bool = False,
) -> str:
    """Resolve a protein/overlay colour spec: mode name, continuous palette, CSS colour, or comma list."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Invalid {field_name}: {raw!r}")
    s = raw.strip()
    if "," in s:
        parts = [c.strip() for c in s.split(",") if c.strip()]
        if not parts:
            raise ValueError(f"Invalid {field_name}: {raw!r}")
        resolver = _resolve_single_protein_color_token if allow_mode_list else resolve_color
        return ",".join(resolver(c) for c in parts)
    return _resolve_single_protein_color_token(s)


def validate_protein_config(cfg: RenderConfig) -> None:
    """Validate protein configuration fields on any :class:`RenderConfig` instance."""
    from xyzrender.protein import VALID_PROTEIN_STYLES

    if cfg.protein_style not in VALID_PROTEIN_STYLES:
        msg = f"Invalid protein_style: {cfg.protein_style!r} (must be one of {', '.join(VALID_PROTEIN_STYLES)})"
        raise ValueError(msg)
    if cfg.protein_color is not None:
        cfg.protein_color = resolve_protein_color_spec(cfg.protein_color, field_name="protein_color")
    if cfg.protein_colors is not None:
        if not cfg.protein_colors:
            raise ValueError("protein_colors must be non-empty when set")
        cfg.protein_colors = [resolve_color(c) for c in cfg.protein_colors]
        if (cfg.protein_color or "").strip().lower() == "ss" and len(cfg.protein_colors) < 3:
            raise ValueError(
                f"protein_colors requires at least 3 colors [helix, strand, coil] for 'ss' mode, "
                f"got {len(cfg.protein_colors)}"
            )
    if cfg.protein_focus is not None and (not isinstance(cfg.protein_focus, str) or not cfg.protein_focus.strip()):
        raise ValueError(f"Invalid protein_focus: {cfg.protein_focus!r} (expected 'ligand' or resname e.g. '6IC')")
    if cfg.protein_opacity is not None and (
        isinstance(cfg.protein_opacity, bool)
        or not isinstance(cfg.protein_opacity, (int, float))
        or not isfinite(cfg.protein_opacity)
        or not (0.0 <= cfg.protein_opacity <= 1.0)
    ):
        raise ValueError("protein_opacity must be in [0, 1]")
    if cfg.protein_outline_width is not None and (
        isinstance(cfg.protein_outline_width, bool)
        or not isinstance(cfg.protein_outline_width, (int, float))
        or not isfinite(cfg.protein_outline_width)
        or cfg.protein_outline_width < 0.0
    ):
        raise ValueError("protein_outline_width must be finite and >= 0")
    if cfg.protein_outline_color is None:
        cfg.protein_outline_color = DEFAULT_PROTEIN_OUTLINE_COLOR
    else:
        resolve_color(cfg.protein_outline_color)


def build_render_config(config_data: dict | RenderConfig, cli_overrides: dict) -> RenderConfig:
    """Own a config and apply explicit, non-None overrides to its fields.

    Raw base and override layers are normalized separately so aliases in the
    base cannot overwrite explicit canonical fields. Typed base values and
    read-only surface assets remain trusted; only preparation-owned mutable
    state is detached.
    """
    fields_map = {} if isinstance(config_data, RenderConfig) else _render_config_fields(config_data)
    fields_map.update(_render_config_fields({key: value for key, value in cli_overrides.items() if value is not None}))
    unknown = sorted(set(fields_map) - _RENDER_CONFIG_FIELDS)
    if unknown:
        msg = f"Unrecognized config key(s): {', '.join(unknown)}"
        raise ValueError(msg)
    cfg = replace(config_data, **fields_map) if isinstance(config_data, RenderConfig) else RenderConfig(**fields_map)
    validate_gradient(cfg)
    validate_surface_config(cfg)
    validate_protein_config(cfg)
    cfg.vectors = deepcopy(cfg.vectors)
    cfg.annotations = list(cfg.annotations)
    cfg.style_regions = list(cfg.style_regions)
    cfg.overlay = copy(cfg.overlay)
    return cfg


def apply_hydrogen_flags(cfg: RenderConfig, *, hy: bool | list[int] | None, no_hy: bool = False) -> None:
    """Single source of truth for --hy / --no-hy logic. Called by CLI and Python API.

    hy=None → hide C-H (default), hy=True → show all, hy=[1,3] → show specific (1-indexed).
    Hydrogens attached to R/S stereocenters remain visible in every mode.
    """
    if no_hy or hy is False:
        cfg.hide_h = True
        cfg.show_h_indices = []
    elif hy is None:
        # Presets that want H always visible (e.g. space-filling) opt out of
        # the auto-hide default by setting auto_hide_h=False.
        if cfg.auto_hide_h:
            cfg.hide_h = True
    elif hy is True:
        cfg.hide_h = False
    elif isinstance(hy, list):
        cfg.hide_h = True
        cfg.show_h_indices = [i - 1 for i in hy]


def build_config(
    config_name: str | Mapping[str, Any] | RenderConfig = "default",
    *,
    canvas_size=None,
    atom_scale=None,
    bond_width=None,
    atom_stroke_width=None,
    bond_color=None,
    bond_outline_color=None,
    bond_outline_width=None,
    ts_color=None,
    ts_element: bool | None = None,
    ts_dash: tuple[float, float] | str | None = None,
    ts_width: float | None = None,
    nci_color=None,
    nci_element: bool | None = None,
    nci_dash: tuple[float, float] | str | None = None,
    nci_width: float | None = None,
    background=None,
    transparent: bool | None = None,
    gradient: bool | Literal["smooth", "bands"] | None = None,
    gradient_bands: int | None = None,
    hue_shift_factor=None,
    light_shift_factor=None,
    saturation_shift_factor=None,
    fog=None,
    fog_strength=None,
    fog_color=None,
    bo=None,
    label_font_size=None,
    vdw_opacity=None,
    vdw_scale=None,
    atom_gradient_strength=None,
    bond_gradient_strength=None,
    vdw_gradient_strength=None,
    hide_bonds: bool | None = None,
    unbond: str | tuple[int, int] | Sequence[str | tuple[int, int]] | None = None,
    bond: str | tuple[int, int] | Sequence[str | tuple[int, int]] | None = None,
    hy: bool | list[int] | None = None,
    no_hy: bool = False,
    orient: bool | None = None,
    opacity=None,
    ts_bonds: list[tuple[int, int]] | None = None,
    nci_bonds: list[tuple[int, int]] | None = None,
    show_vdw: bool | None = None,
    vdw_indices: list[int] | None = None,
    show_indices: bool | None = None,
    idx_format: str | None = None,
    atom_cmap: dict[int, float] | None = None,
    cmap_range: tuple[float, float] | None = None,
    cmap_palette: str | None = None,
    cbar: bool | None = None,
    cmap_symm: bool | None = None,
    haptic: bool | None = None,
    auto_align: bool | None = None,
    vector_scale: float | None = None,
    vector_color: str | None = None,
    cell_color: str | None = None,
    cell_width: float | None = None,
    ghost_opacity: float | None = None,
    mol_color: str | None = None,
    bond_color_by_element: bool | None = None,
    bond_gradient: bool | None = None,
    dof: bool | None = None,
    dof_strength: float | None = None,
    glow_strength: float | None = None,
    radius_scale: list[tuple[str | list[int], float]] | None = None,
    surface_style: str | None = None,
    surface_bands: int | None = None,
    surface_gradient_strength: float | None = None,
    surface_outline_width: float | None = None,
    surface_outline_color: str | None = None,
    surf_color: str | None = None,
    surf_probe: float | None = None,
    surf_layer: str | None = None,
    surf_opacity: float | None = None,
    void_color: str | None = None,
    void_probe: float | None = None,
    void_opacity: float | None = None,
    protein_style: str | None = None,
    protein_color: str | None = None,
    protein_colors: list[str] | None = None,
    protein_opacity: float | None = None,
    protein_outline_width: float | None = None,
    protein_outline_color: str | None = None,
    protein_focus: str | None = None,
    protein_pocket_labels: bool | None = None,
    sidechain_blend: bool | None = None,
) -> RenderConfig:
    """Build a :class:`~xyzrender.types.RenderConfig` from a preset and style kwargs.

    Parameters
    ----------
    config_name:
        Preset name (``"default"``, ``"flat"``, ``"paton"``, …) or path to a
        custom JSON config file, a mapping using the same preset schema, or
        an existing RenderConfig. The returned working config is owned.
    canvas_size, atom_scale, bond_width, …:
        Style overrides; any ``None`` value falls back to the preset default.
    orient:
        ``True`` / ``False`` to force / suppress PCA auto-orientation.
        ``None`` (default) preserves the base; fresh presets enable it unless
        they specify ``auto_orient``.
    ts_bonds, nci_bonds:
        Manual TS / NCI bond overlays as 0-indexed atom pairs.
    show_vdw:
        Enable the translucent VdW sphere overlay.
    vdw_indices:
        0-indexed atom subset for the VdW sphere overlay. ``None`` selects all
        atoms when ``show_vdw=True``; an empty list selects no atoms.
    show_indices:
        Enable atom index labels.
    atom_cmap:
        Atom property colour map (0-indexed keys).

    Returns
    -------
    RenderConfig
        Ready to pass to :func:`~xyzrender.render` as ``config=``.

    Example
    -------
    ::

        cfg = build_config("flat", atom_scale=1.5, gradient=False)
        render(mol1, config=cfg)
        render(mol2, config=cfg)

    Bond/index/cmap params use **0-indexed** atom numbering (the internal
    convention). Source requests passed to render/render_gif instead use
    public 1-indexed numbering and bind against the admitted model there.
    """
    if isinstance(config_name, RenderConfig):
        config_data = config_name
        default_hydrogens = False
    else:
        definition = load_config(config_name, merge_defaults=False)
        default_hydrogens = "hide_h" not in definition
        config_data = _merge_onto_default(definition)
        config_data.setdefault("auto_orient", True)
    overrides = {
        "canvas_size": canvas_size,
        "atom_scale": atom_scale,
        "bond_width": bond_width,
        "atom_stroke_width": atom_stroke_width,
        "bond_color": bond_color,
        "bond_outline_color": bond_outline_color,
        "bond_outline_width": bond_outline_width,
        "ts_color": ts_color,
        "ts_element": ts_element,
        "ts_dash": ts_dash,
        "ts_width": ts_width,
        "nci_color": nci_color,
        "nci_element": nci_element,
        "nci_dash": nci_dash,
        "nci_width": nci_width,
        "background": background,
        "gradient": gradient,
        "gradient_bands": gradient_bands,
        "hue_shift_factor": hue_shift_factor,
        "light_shift_factor": light_shift_factor,
        "saturation_shift_factor": saturation_shift_factor,
        "fog": fog,
        "fog_strength": fog_strength,
        "fog_color": fog_color,
        "bond_orders": bo,
        "label_font_size": label_font_size,
        "vdw_opacity": vdw_opacity,
        "vdw_scale": vdw_scale,
        "atom_gradient_strength": atom_gradient_strength,
        "bond_gradient_strength": bond_gradient_strength,
        "vdw_gradient_strength": vdw_gradient_strength,
        "transparent": transparent,
        "hide_bonds": hide_bonds,
        "auto_orient": orient,
        "surface_opacity": opacity,
        "ts_bonds": ts_bonds,
        "nci_bonds": nci_bonds,
        "unbond": unbond,
        "bond": bond,
        "show_vdw": show_vdw,
        "vdw_indices": vdw_indices,
        "show_indices": show_indices,
        "idx_format": idx_format,
        "atom_cmap": atom_cmap,
        "cmap_range": cmap_range,
        "cmap_palette": cmap_palette,
        "cbar": cbar,
        "cmap_symm": cmap_symm,
        "haptic": haptic,
        "auto_align": auto_align,
        "vector_scale": vector_scale,
        "vector_color": vector_color,
        "cell_color": cell_color,
        "cell_line_width": cell_width,
        "periodic_image_opacity": ghost_opacity,
        "mol_color": mol_color,
        "bond_color_by_element": bond_color_by_element,
        "bond_gradient": bond_gradient,
        "dof": dof,
        "dof_strength": dof_strength,
        "glow_strength": glow_strength,
        "radius_scale": radius_scale,
        "surface_style": surface_style,
        "surface_bands": surface_bands,
        "surface_gradient_strength": surface_gradient_strength,
        "surface_outline_width": surface_outline_width,
        "surface_outline_color": surface_outline_color,
        "surf_color": surf_color,
        "surf_probe": surf_probe,
        "surf_layer": surf_layer,
        "surf_opacity": surf_opacity,
        "void_color": void_color,
        "void_probe": void_probe,
        "void_opacity": void_opacity,
        "protein_style": protein_style,
        "protein_color": protein_color,
        "protein_colors": protein_colors,
        "protein_opacity": protein_opacity,
        "protein_outline_width": protein_outline_width,
        "protein_outline_color": protein_outline_color,
        "protein_focus": protein_focus,
        "protein_pocket_labels": protein_pocket_labels,
        "sidechain_blend": sidechain_blend,
    }
    if bond_color is not None and bond_color_by_element is None:
        overrides["bond_color_by_element"] = False

    cfg = build_render_config(config_data, overrides)
    if hy is not None or no_hy or default_hydrogens:
        apply_hydrogen_flags(cfg, hy=hy, no_hy=no_hy)
    return cfg


def build_region_config(config_name: str = "default", **overrides) -> RenderConfig:
    """Build a :class:`RenderConfig` for use as a :class:`StyleRegion` config.

    Only per-atom/bond fields are meaningful; global fields (canvas, fog,
    surfaces) are ignored by the renderer for region configs.
    """
    config_data = load_config(config_name)
    return build_render_config(config_data, overrides)


def build_surface_params(
    cfg: RenderConfig,
    overrides: SurfaceOverrides,
    *,
    has_mo: bool = False,
    has_dens: bool = False,
    has_esp: bool = False,
    has_nci: bool = False,
) -> tuple[MOParams | None, DensParams | None, ESPParams | None, NCIParams | None]:
    """Merge ``cfg`` defaults with per-render ``overrides`` into typed ``*Params``.

    Returns ``None`` for any surface that is not active (``has_*`` flag is
    ``False``), so callers can use simple ``if params:`` checks.
    """
    mo_params: MOParams | None = None
    dens_params: DensParams | None = None
    esp_params: ESPParams | None = None
    nci_params: NCIParams | None = None

    iso = overrides.iso
    cols = normalize_cube_color(overrides.cube_color)

    if has_mo:
        if cols is not None:
            if len(cols) != 2:
                raise ValueError("--mo requires 2 colors (POS NEG), got 1")
            pos_c, neg_c = cols
        else:
            pos_c, neg_c = cfg.mo_pos_color, cfg.mo_neg_color
        mo_params = MOParams(
            isovalue=iso if iso is not None else cfg.mo_isovalue,
            pos_color=pos_c,
            neg_color=neg_c,
        )

    if has_dens:
        if cols is not None:
            if len(cols) != 1:
                raise ValueError("--dens takes 1 color, got 2; use --mo or --cube for bipolar ±iso")
            dens_c = cols[0]
        else:
            dens_c = cfg.dens_color
        dens_params = DensParams(
            isovalue=iso if iso is not None else cfg.dens_isovalue,
            color=dens_c,
        )

    if has_esp:
        if cols is not None:
            raise ValueError(
                "cube_color applies to single-color or bipolar cubes; use --cmap-palette for --esp / --cube-map"
            )
        esp_params = ESPParams(
            isovalue=iso if iso is not None else cfg.dens_isovalue,
        )

    if has_nci:
        if cols is not None:
            if len(cols) != 1:
                raise ValueError("--nci-surf takes 1 color for uniform mode, got 2")
            if overrides.nci_mode is not None and overrides.nci_mode != "uniform":
                raise ValueError("Cannot combine --nci-mode with --cube-color")
            nci_color_mode = "uniform"
            nci_color = resolve_color(cols[0])
        else:
            nci_mode = overrides.nci_mode or cfg.nci_mode
            if nci_mode in ("mapped", "avg"):
                nci_color_mode = nci_mode
                nci_color = "forestgreen"
            elif nci_mode == "uniform":
                nci_color_mode = "uniform"
                nci_color = "forestgreen"
            else:
                nci_color_mode = "uniform"
                nci_color = _resolve_nci_mode_color(nci_mode)
        nci_params = NCIParams(
            isovalue=iso if iso is not None else cfg.nci_isovalue,
            color=nci_color,
            color_mode=nci_color_mode,
            dens_cutoff=overrides.nci_cutoff,
        )

    return mo_params, dens_params, esp_params, nci_params
