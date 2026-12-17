"""Pure-vector SVG protein cartoon, cylinder & tube overlay builder.

Emits depth-sorted ``(z_depth, svg_lines)`` items directly into ``renderer.py``'s
native painter queue so ribbons interleave in true 3D depth with native
``xyzrender`` ligands, interacting pocket side chains, metal ions, dashed NCIs,
``--surf`` molecular surfaces, and ``render_gif`` rotations.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from xyzrender.colors import (
    PLDDT_COLORS,
    Color,
    blend_fog,
    discrete_palette,
    fog_alpha,
    palette_color,
    resolve_color,
    surface_shading_ramp,
)
from xyzrender.contours import LIGHT_DIR, fmt_coord
from xyzrender.protein_io import ProteinData, Residue, transform_protein_points
from xyzrender.types import DEFAULT_PROTEIN_OUTLINE_WIDTH

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import networkx as nx

    from xyzrender.types import RenderConfig, SceneState
    from xyzrender.utils import RigidTransform

_PROT_SEQ = itertools.count(1)
_LIGHT_X, _LIGHT_Y, _LIGHT_Z = float(LIGHT_DIR[0]), float(LIGHT_DIR[1]), float(LIGHT_DIR[2])
_BETA_ARROW_FLARE = 2.0

logger = logging.getLogger(__name__)

# Publication-ready default secondary-structure palette (named CSS4 colors)
DEFAULT_SS_COLORS: dict[str, str] = {
    "H": resolve_color("indianred"),  # warm coral-red alpha-helix
    "E": resolve_color("steelblue"),  # steel-blue beta-strand
    "C": resolve_color("lightslategray"),  # cool slate coil/loop
}

VALID_PROTEIN_STYLES: tuple[str, ...] = ("cartoon", "cylinders", "tube")
VALID_PROTEIN_COLOR_MODES: tuple[str, ...] = ("auto", "ss", "chain", "rainbow", "plddt", "bfactor")
VALID_PROTEIN_SURF_MODES: tuple[str, ...] = ("hydrophobicity", "chain")


def effective_protein_opacity(cfg: RenderConfig) -> float:
    """Resolve effective ribbon opacity (auto-softens to ``0.65`` under ``--focus`` unless explicitly set)."""
    if cfg.protein_opacity is not None:
        return float(cfg.protein_opacity)
    return 0.65 if cfg.protein_focus else 1.0


@dataclass(frozen=True, slots=True)
class _RibbonCtx:
    """Shared per-render projection, shading, outline & output context for ribbon helpers."""

    cfg: RenderConfig
    rot: np.ndarray
    rep: str
    shading: str
    opacity: float
    continuous_color: bool
    to_svg: Callable[[np.ndarray], np.ndarray]
    scale: float
    z_max: float
    z_span: float
    fog_col: Color
    out_w: float
    out_hex: str
    sub: int
    defs: list[str] = field(default_factory=list)
    style_rules: dict[str, str] = field(default_factory=dict)
    overlays: list[tuple[float, list[str]]] = field(default_factory=list)
    ramp_cache: dict[tuple[str, int, float], list[str]] = field(default_factory=dict)

    def css_class(self, name: str, rule: str) -> str:
        """Register a deterministic SVG 1.1 ``<style>`` class once per render and return its name."""
        self.style_rules.setdefault(name, rule)
        return name

    @property
    def is_translucent(self) -> bool:
        return self.opacity < 0.999

    @property
    def op_attr(self) -> str:
        return f' opacity="{self.opacity:.2f}"' if self.is_translucent else ""

    def fog(self, hex_col: str, z: float) -> str:
        if not self.cfg.fog or self.cfg.fog_strength <= 0:
            return hex_col
        d = (self.z_max - z) / self.z_span
        depth = 0.0 if d <= 0.0 else (1.0 if d >= 1.0 else d)
        alpha = fog_alpha(depth, self.cfg.fog_strength) * 0.72
        return hex_col if alpha <= 0.005 else blend_fog(hex_col, self.fog_col, alpha)

    def shade(
        self, base_hex: str, normal_3d: np.ndarray | tuple[float, float, float], *, face_kind: str = "outer"
    ) -> str:
        return _shade_ribbon_color(
            base_hex, normal_3d, face_kind=face_kind, shading=self.shading, cfg=self.cfg, ramp_cache=self.ramp_cache
        )


@dataclass(frozen=True, slots=True)
class _SplineTrack:
    """Evaluated per-segment Catmull-Rom ribbon geometry and per-sample attributes."""

    sp: np.ndarray
    sp_2d: np.ndarray
    left_2d: np.ndarray
    right_2d: np.ndarray
    s_n: np.ndarray
    s_w: np.ndarray
    s_ss: list[str]
    s_col: list[str]
    s_hl: list[bool]
    s_skip: np.ndarray
    is_ribbon: np.ndarray
    in_arrow: np.ndarray


# ---------------------------------------------------------------------------
# Spline, colour & shading helpers
# ---------------------------------------------------------------------------


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=float)


def _safe_perp(t: np.ndarray) -> np.ndarray:
    """Return a deterministic unit vector perpendicular to unit vector *t* (never collinear)."""
    ref = np.array([1.0, 0.0, 0.0], dtype=float) if abs(float(t[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=float)
    return _unit(np.cross(t, ref))


def _centripetal_catmull_rom(pts: np.ndarray, sub: int = 8) -> np.ndarray:
    """Evaluate a centripetal Catmull-Rom spline through ``(N, 3)`` control points (vectorized)."""
    n = len(pts)
    if n < 2:
        return pts.copy()
    ext = np.empty((n + 2, 3), dtype=float)
    ext[1:-1] = pts
    ext[0] = 2.0 * pts[0] - pts[1]
    ext[-1] = 2.0 * pts[-1] - pts[-2]
    p0, p1, p2, p3 = ext[:-3], ext[1:-2], ext[2:-1], ext[3:]
    d01 = np.maximum(np.linalg.norm(p1 - p0, axis=1), 1e-4) ** 0.5
    d12 = np.maximum(np.linalg.norm(p2 - p1, axis=1), 1e-4) ** 0.5
    d23 = np.maximum(np.linalg.norm(p3 - p2, axis=1), 1e-4) ** 0.5
    t1 = d01[:, None]
    t2 = (d01 + d12)[:, None]
    t3 = (d01 + d12 + d23)[:, None]
    fracs = np.arange(sub, dtype=float) / sub
    t = t1 + fracs[None, :] * d12[:, None]
    w21 = (t2 - t) / (t2 - t1)
    w12 = (t - t1) / (t2 - t1)
    a1 = ((t1 - t) / t1)[:, :, None] * p0[:, None, :] + (t / t1)[:, :, None] * p1[:, None, :]
    a2 = w21[:, :, None] * p1[:, None, :] + w12[:, :, None] * p2[:, None, :]
    a3 = ((t3 - t) / (t3 - t2))[:, :, None] * p2[:, None, :] + ((t - t2) / (t3 - t2))[:, :, None] * p3[:, None, :]
    b1 = ((t2 - t) / t2)[:, :, None] * a1 + (t / t2)[:, :, None] * a2
    b2 = ((t3 - t) / (t3 - t1))[:, :, None] * a2 + ((t - t1) / (t3 - t1))[:, :, None] * a3
    seg_pts = (w21[:, :, None] * b1 + w12[:, :, None] * b2).reshape(-1, 3)
    return np.vstack([seg_pts, pts[-1:]])


def _poly_d(pts_2d: np.ndarray, *, closed: bool = True) -> str:
    coords = (np.round(pts_2d, 1) + 0.0).tolist()
    x0, y0 = coords[0]
    parts = [f"M{x0:g} {y0:g}"]
    parts.extend(f"L{x:g} {y:g}" for x, y in coords[1:])
    if closed:
        parts.append("Z")
    return "".join(parts)


def _plddt_hex(score: float) -> str:
    for thr, hx in PLDDT_COLORS:
        if score >= thr:
            return hx
    return PLDDT_COLORS[-1][1]


def _resolve_plddt_scale(protein: ProteinData) -> float:
    """Validate pLDDT B-factor values and return multiplier (100.0 for 0-1 fractional models, else 1.0)."""
    vals = [r.bfactor for ch in protein.chains.values() for r in ch if math.isfinite(r.bfactor)]
    if not vals or max(vals) <= 0.0:
        msg = (
            f"protein_color='plddt' requires per-residue pLDDT confidence values in the B-factor column "
            f"({protein.name!r} has no positive values)"
        )
        raise ValueError(msg)
    max_b = max(vals)
    if max_b > 100.0:
        msg = (
            f"protein_color='plddt' expects values in 0-100 (or 0-1), got max={max_b:.1f} in {protein.name!r}; "
            "use --protein-color bfactor for crystallographic B-factors"
        )
        raise ValueError(msg)
    if max_b <= 1.0:
        logger.info("Detected 0-1 fractional pLDDT values in %s (max=%.2f); scaling by 100", protein.name, max_b)
        return 100.0
    if max_b < 50.0:
        logger.warning(
            "protein_color='plddt': max B-factor in %s is %.1f (< 50); "
            "file may hold crystallographic B-factors (use --protein-color bfactor instead)",
            protein.name,
            max_b,
        )
    return 1.0


def _resolve_bfactor_range(protein: ProteinData) -> tuple[float, float]:
    """Validate and return ``(vmin, vmax)`` for continuous per-residue B-factor colouring."""
    vals = [r.bfactor for ch in protein.chains.values() for r in ch if math.isfinite(r.bfactor)]
    if not vals or max(vals) <= 0.0:
        msg = f"protein_color='bfactor' requires positive per-residue B-factor values ({protein.name!r} has none)"
        raise ValueError(msg)
    lo, hi = min(vals), max(vals)
    return (lo, hi) if hi > lo else (lo, lo + 1.0)


@dataclass(frozen=True)
class _ColorPlan:
    """Pre-resolved residue colour strategy (parsed once per protein, zero per-residue parsing)."""

    mode: str
    palette_name: str | None
    chain_palette: list[str]
    ss_map: dict[str, str]
    custom_chain_parts: list[str] | None = None
    single_hex: str | None = None
    plddt_scale: float = 1.0
    bfactor_range: tuple[float, float] = (0.0, 1.0)

    def color_for(self, res: Residue, res_idx: int, n_res: int, chain_idx: int) -> str:
        if self.mode == "ss":
            return self.ss_map.get(res.ss, self.ss_map["C"])
        if self.mode == "chain":
            return self.chain_palette[chain_idx % len(self.chain_palette)]
        if self.mode == "rainbow":
            return palette_color(self.palette_name or "roma", res_idx / max(n_res - 1, 1)).hex
        if self.mode == "plddt":
            return _plddt_hex(res.bfactor * self.plddt_scale)
        if self.mode == "bfactor":
            lo, hi = self.bfactor_range
            t = max(0.0, min(1.0, (res.bfactor - lo) / max(hi - lo, 1e-6)))
            return palette_color(self.palette_name or "coolwarm", t).hex
        if self.custom_chain_parts is not None:
            return self.custom_chain_parts[chain_idx % len(self.custom_chain_parts)]
        assert self.single_hex is not None
        return self.single_hex


def resolve_protein_palette(name: str) -> str | None:
    """Return canonical ``PALETTES`` key if *name* is a built-in continuous palette (case-insensitive)."""
    from xyzrender.colors import PALETTES

    low = name.strip().lower()
    for key in PALETTES:
        if key.lower() == low:
            return key
    return None


def _prepare_color_plan(
    color_spec: str | None,
    n_chains: int,
    palette_name: str | None,
    protein_colors: list[str] | None,
    *,
    protein: ProteinData | None = None,
) -> _ColorPlan:
    raw = (color_spec or "auto").strip()
    mode = raw.lower()
    if mode == "auto":
        mode = "ss" if n_chains <= 1 else "chain"

    resolved_cfg: list[str] | None = None
    if protein_colors is not None:
        resolved_cfg = [resolve_color(c.strip()) for c in protein_colors if c and c.strip()]
        if not resolved_cfg:
            msg = "protein_colors must contain at least one valid color"
            raise ValueError(msg)

    if mode == "ss" and resolved_cfg is not None and len(resolved_cfg) < 3:
        msg = f"protein_colors requires at least 3 colors [helix, strand, coil] for 'ss' mode, got {len(resolved_cfg)}"
        raise ValueError(msg)

    ss_map = (
        {"H": resolved_cfg[0], "E": resolved_cfg[1], "C": resolved_cfg[2]}
        if resolved_cfg is not None and len(resolved_cfg) >= 3
        else DEFAULT_SS_COLORS
    )
    canon_pal = resolve_protein_palette(palette_name) if palette_name else None
    chain_palette: list[str] = (
        (resolved_cfg if resolved_cfg is not None else discrete_palette(canon_pal or palette_name, n_chains))
        if mode == "chain"
        else []
    )

    if mode in ("rainbow", "bfactor"):
        if palette_name and canon_pal is None:
            msg = f"Unknown continuous palette {palette_name!r} for protein {mode} coloring"
            raise ValueError(msg)
        bf_range = _resolve_bfactor_range(protein) if (mode == "bfactor" and protein is not None) else (0.0, 1.0)
        return _ColorPlan(
            mode=mode, palette_name=canon_pal, chain_palette=chain_palette, ss_map=ss_map, bfactor_range=bf_range
        )
    if mode == "plddt":
        p_scale = _resolve_plddt_scale(protein) if protein is not None else 1.0
        return _ColorPlan(
            mode=mode, palette_name=canon_pal, chain_palette=chain_palette, ss_map=ss_map, plddt_scale=p_scale
        )
    if mode in ("ss", "chain"):
        return _ColorPlan(mode=mode, palette_name=canon_pal, chain_palette=chain_palette, ss_map=ss_map)
    pal_name = resolve_protein_palette(raw)
    if pal_name is not None:
        return _ColorPlan(mode="rainbow", palette_name=pal_name, chain_palette=chain_palette, ss_map=ss_map)
    if "," in raw:
        parts = [resolve_color(c.strip()) for c in raw.split(",") if c.strip()]
        if not parts:
            msg = f"Invalid protein_color list: {color_spec!r}"
            raise ValueError(msg)
        return _ColorPlan(
            mode="custom_chains",
            palette_name=canon_pal,
            chain_palette=chain_palette,
            ss_map=ss_map,
            custom_chain_parts=parts,
        )
    return _ColorPlan(
        mode="single",
        palette_name=canon_pal,
        chain_palette=chain_palette,
        ss_map=ss_map,
        single_hex=resolve_color(raw),
    )


def _darken_cached(
    base_hex: str,
    strength: float,
    cfg: RenderConfig,
    ramp_cache: dict[tuple[str, int, float], list[str]],
    tag: int,
) -> str:
    st = round(strength, 3)
    key = (base_hex, tag, st)
    cached = ramp_cache.get(key)
    if cached is None:
        base = Color.from_hex(base_hex)
        _, lightness, saturation = base.to_hls()
        sat_weight = min(1.0, max(0.0, (saturation - 0.05) / 0.15))
        # Attenuate multiplicative darkening on very light / pastel / white bases (l > 0.65)
        # so white ribbons shade to clean soft silver inside helices instead of harsh charcoal.
        hi_l_damp = 1.0 - 0.58 * min(1.0, max(0.0, (lightness - 0.65) / 0.35))
        dark = base.darken(
            strength=st,
            hue_shift_factor=cfg.hue_shift_factor * sat_weight,
            light_shift_factor=cfg.light_shift_factor * hi_l_damp,
            saturation_shift_factor=cfg.saturation_shift_factor * sat_weight,
        )
        cached = [dark.hex]
        ramp_cache[key] = cached
    return cached[0]


def _shade_ribbon_color(
    base_hex: str,
    normal_3d: np.ndarray | tuple[float, float, float],
    *,
    face_kind: str,  # "outer" | "inner_helix" | "flip_sheet"
    shading: str,
    cfg: RenderConfig,
    ramp_cache: dict[tuple[str, int, float], list[str]],
) -> str:
    """Shade one ribbon tile via ``flat`` (with dark inner helix/flip side) or ``banded``."""
    strength_scale = max(0.0, cfg.surface_gradient_strength / 1.25)

    # Concave inside of an alpha-helix is always consistently darkened (capped so high
    # surface_gradient_strength enhances contrast without crushing interiors to black)
    if face_kind == "inner_helix":
        inner_hex = _darken_cached(base_hex, 1.15 * min(1.35, max(0.55, strength_scale)), cfg, ramp_cache, -1)
        if shading == "flat" or strength_scale <= 0:
            return inner_hex
        nx, ny, nz = float(normal_3d[0]), float(normal_3d[1]), float(normal_3d[2])
        d = 0.5 * (-(nx * _LIGHT_X + ny * _LIGHT_Y + nz * _LIGHT_Z)) + 0.5
        ndotl = 0.0 if d <= 0.0 else (1.0 if d >= 1.0 else d)
        n_in = max(3, min(cfg.surface_bands, 16)) if cfg.surface_bands is not None else 12
        st = round(0.45 * strength_scale, 3)
        key = (inner_hex, n_in, st)
        ramp = ramp_cache.get(key)
        if ramp is None:
            ramp = surface_shading_ramp(inner_hex, n_in, cfg, strength=st)
            ramp_cache[key] = ramp
        return ramp[min(n_in - 1, max(0, int(ndotl * n_in)))]

    # Twisted underside of a beta-sheet gets gentle flip-side darkening
    if face_kind == "flip_sheet":
        flip_hex = _darken_cached(base_hex, 0.45 * max(0.55, strength_scale), cfg, ramp_cache, -2)
        if shading == "flat" or strength_scale <= 0:
            return flip_hex
        base_hex = flip_hex

    if shading == "flat" or strength_scale <= 0:
        return base_hex

    nx, ny, nz = float(normal_3d[0]), float(normal_3d[1]), float(normal_3d[2])
    if face_kind == "flip_sheet":
        nx, ny, nz = -nx, -ny, -nz
    d = 0.5 * (nx * _LIGHT_X + ny * _LIGHT_Y + nz * _LIGHT_Z) + 0.5
    ndotl = 0.0 if d <= 0.0 else (1.0 if d >= 1.0 else d)
    # Ribbon tiles are already individual SVG quads, so 24 smooth ramp bins cost zero extra
    # SVG paths/bytes while preventing band-popping during 360-degree GIF rotations.
    n_bands = max(2, min(cfg.surface_bands, 32)) if cfg.surface_bands is not None else 24
    st = round(1.05 * strength_scale, 3)
    key = (base_hex, n_bands, st)
    ramp = ramp_cache.get(key)
    if ramp is None:
        ramp = surface_shading_ramp(base_hex, n_bands, cfg, strength=st)
        ramp_cache[key] = ramp
    return ramp[min(n_bands - 1, max(0, int(ndotl * n_bands)))]


# ---------------------------------------------------------------------------
# Cylinder helix & coil bridge emitters
# ---------------------------------------------------------------------------


def _emit_helix_cylinder(ctx: _RibbonCtx, p0: np.ndarray, p1: np.ndarray, radius_ang: float, base_hex: str) -> None:
    """Emit a 3D shaded pipe/cylinder for an alpha-helix."""
    axis_3d = p1 - p0
    length_3d = float(np.linalg.norm(axis_3d))
    if length_3d < 1e-4:
        return
    u3 = axis_3d / length_3d
    s0, s1 = ctx.to_svg(p0), ctx.to_svg(p1)
    d2 = s1 - s0
    l2 = float(np.linalg.norm(d2))
    r_px = max(radius_ang * ctx.scale, 4.0)
    z_mid = 0.5 * float(p0[2] + p1[2])
    z_sort = z_mid - 0.12

    if l2 < 1.0:
        col = ctx.fog(base_hex, z_mid)
        stroke = (
            f' stroke="{ctx.fog(ctx.out_hex, z_mid)}" stroke-width="{ctx.out_w:.2f}"'
            if ctx.out_w > 0
            else ' stroke="none"'
        )
        ctx.overlays.append(
            (
                z_sort,
                [
                    f'  <circle cx="{fmt_coord(s0[0])}" cy="{fmt_coord(s0[1])}" '
                    f'r="{fmt_coord(r_px)}" fill="{col}"{stroke}{ctx.op_attr}/>'
                ],
            )
        )
        return

    u2 = d2 / l2
    perp2 = np.array([-u2[1], u2[0]])
    ry = max(r_px * abs(float(u3[2])), 1.2)
    ang_deg = math.degrees(math.atan2(float(perp2[1]), float(perp2[0])))
    front_pt, back_pt = (s0, s1) if p0[2] >= p1[2] else (s1, s0)

    base_fog = ctx.fog(base_hex, z_mid)
    strength_scale = max(0.0, ctx.cfg.surface_gradient_strength / 1.25)
    if ctx.shading == "flat" or strength_scale <= 0:
        fill_body = base_fog
        cap_col = ctx.fog(_darken_cached(base_hex, 0.45, ctx.cfg, ctx.ramp_cache, -3), z_mid)
    else:
        gid = f"pcyl{next(_PROT_SEQ)}"
        ramp = surface_shading_ramp(base_fog, 5, ctx.cfg, strength=1.10 * strength_scale)
        perp_lit = -perp2 if float(perp2[0] * LIGHT_DIR[0] - perp2[1] * LIGHT_DIR[1]) < 0 else perp2
        mid_pt = 0.5 * (back_pt + front_pt)
        p_hi = mid_pt + perp_lit * r_px
        p_lo = mid_pt - perp_lit * r_px
        ctx.defs.append(
            f'    <linearGradient id="{gid}" gradientUnits="userSpaceOnUse" '
            f'x1="{fmt_coord(p_hi[0])}" y1="{fmt_coord(p_hi[1])}" '
            f'x2="{fmt_coord(p_lo[0])}" y2="{fmt_coord(p_lo[1])}">'
            f'<stop offset="0%" stop-color="{ramp[4]}"/>'
            f'<stop offset="30%" stop-color="{ramp[3]}"/>'
            f'<stop offset="65%" stop-color="{ramp[1]}"/>'
            f'<stop offset="100%" stop-color="{ramp[0]}"/>'
            f"</linearGradient>"
        )
        fill_body, cap_col = f"url(#{gid})", ramp[2]

    out_c = ctx.fog(ctx.out_hex, z_mid)
    stroke_attr = f' stroke="{out_c}" stroke-width="{ctx.out_w:.2f}"' if ctx.out_w > 0 else ' stroke="none"'

    c0, c1 = back_pt + perp2 * r_px, front_pt + perp2 * r_px
    c2, c3 = front_pt - perp2 * r_px, back_pt - perp2 * r_px
    body_d = _poly_d(np.array([c0, c1, c2, c3]), closed=True)
    side_d = _poly_d(np.array([c0, c1]), closed=False) + _poly_d(np.array([c3, c2]), closed=False)
    back_cap_d = (
        f"M{fmt_coord(c0[0])} {fmt_coord(c0[1])}"
        f"A{fmt_coord(r_px)} {fmt_coord(ry)} {ang_deg:.1f} 0 1 {fmt_coord(c3[0])} {fmt_coord(c3[1])}"
        f"A{fmt_coord(r_px)} {fmt_coord(ry)} {ang_deg:.1f} 0 1 {fmt_coord(c0[0])} {fmt_coord(c0[1])}Z"
    )

    lines: list[str] = []
    if ctx.op_attr:
        lines.append(f"  <g{ctx.op_attr}>")
    lines.append(f'  <path d="{back_cap_d}" fill="{fill_body}"{stroke_attr}/>')
    lines.append(f'  <path d="{body_d}" fill="{fill_body}" stroke="none"/>')
    if ctx.out_w > 0:
        lines.append(
            f'  <path d="{side_d}" fill="none" stroke="{out_c}" stroke-width="{ctx.out_w:.2f}" stroke-linecap="round"/>'
        )
    lines.append(
        f'  <ellipse cx="{fmt_coord(front_pt[0])}" cy="{fmt_coord(front_pt[1])}" rx="{fmt_coord(r_px)}" '
        f'ry="{fmt_coord(ry)}" transform="rotate({ang_deg:.1f} {fmt_coord(front_pt[0])} {fmt_coord(front_pt[1])})" '
        f'fill="{cap_col}"{stroke_attr}/>'
    )
    if ctx.op_attr:
        lines.append("  </g>")
    ctx.overlays.append((z_sort, lines))


def _emit_coil_bridge(
    ctx: _RibbonCtx, p0_2d: np.ndarray, p1_2d: np.ndarray, r_px: float, fill_col: str, z_fog: float, z_sort: float
) -> None:
    """Emit a rounded coil connector between two 2D points (cylinder caps & arrow exits)."""
    if float(np.linalg.norm(p1_2d - p0_2d)) < 0.8:
        return
    d_c = _poly_d(np.array([p0_2d, p1_2d]), closed=False)
    lines: list[str] = []
    if ctx.op_attr:
        lines.append(f"  <g{ctx.op_attr}>")
    if ctx.out_w > 0:
        out_c = ctx.fog(ctx.out_hex, z_fog)
        lines.append(
            f'  <path d="{d_c}" fill="none" stroke="{out_c}" '
            f'stroke-width="{2.0 * r_px + 1.7 * ctx.out_w:.2f}" stroke-linecap="round"/>'
        )
    lines.append(
        f'  <path d="{d_c}" fill="none" stroke="{fill_col}" stroke-width="{2.0 * r_px:.2f}" stroke-linecap="round"/>'
    )
    if ctx.op_attr:
        lines.append("  </g>")
    ctx.overlays.append((z_sort, lines))


# ---------------------------------------------------------------------------
# Modular ribbon frame, width & tile builders
# ---------------------------------------------------------------------------


def _compute_helix_spline_frames(
    ca: np.ndarray,
    i0: int,
    i1: int,
    sp: np.ndarray,
    s_t: np.ndarray,
    s_ss_arr: np.ndarray,
    sub: int,
    s_b: np.ndarray,
    s_n: np.ndarray,
) -> None:
    """Populate exact continuous outward normals ``s_n`` & width vectors ``s_b`` along a helix run.

    Evaluated directly at spline resolution against the smooth helix axis curve
    so consecutive residues (~100 deg per step) never suffer >90 deg interpolation flips.
    """
    m = len(sp)
    k0 = max(0, i0 * sub - sub // 2)
    k1 = min(m, (i1 - 1) * sub + sub // 2 + 1)
    ks = np.array([k for k in range(k0, k1) if s_ss_arr[k] == "H"], dtype=np.intp)
    if ks.size == 0:
        return
    rf = ks.astype(float) / sub
    if i1 - i0 >= 5:
        c_idx = np.arange(i0, i1 - 3, dtype=float) + 1.5
        cents = np.array([ca[r : r + 4].mean(axis=0) for r in range(i0, i1 - 3)], dtype=float)
        ax = np.empty((ks.size, 3), dtype=float)
        lo_m, hi_m = rf < c_idx[0], rf > c_idx[-1]
        for d in range(3):
            vals = np.interp(rf, c_idx, cents[:, d])
            if lo_m.any():
                vals[lo_m] = cents[0, d] + (rf[lo_m] - c_idx[0]) * (cents[1, d] - cents[0, d])
            if hi_m.any():
                vals[hi_m] = cents[-1, d] + (rf[hi_m] - c_idx[-1]) * (cents[-1, d] - cents[-2, d])
            ax[:, d] = vals
    elif i1 - i0 == 4:
        c0 = ca[i0:i1].mean(axis=0)
        d_ax = _unit((ca[i1 - 1] + ca[i1 - 2]) - (ca[i0] + ca[i0 + 1]))
        ax = c0 + ((sp[ks] - c0) @ d_ax)[:, None] * d_ax
    else:
        c0 = ca[i0:i1].mean(axis=0)
        d_ax = _unit(ca[i1 - 1] - ca[i0]) if i1 - i0 >= 2 else _safe_perp(s_t[ks[0]])
        ax = c0 + ((sp[ks] - c0) @ d_ax)[:, None] * d_ax

    t_h = s_t[ks]
    rad = sp[ks] - ax
    rad_orth = rad - (rad * t_h).sum(axis=1, keepdims=True) * t_h
    rn = np.linalg.norm(rad_orth, axis=1, keepdims=True)
    n_out = np.where(rn > 1e-4, rad_orth / np.maximum(rn, 1e-12), 0.0)
    for idx_bad in np.flatnonzero(rn[:, 0] <= 1e-4).tolist():
        n_out[idx_bad] = _safe_perp(t_h[idx_bad])

    b_out = np.cross(t_h, n_out)
    bn = np.linalg.norm(b_out, axis=1, keepdims=True)
    b_out = np.where(bn > 1e-4, b_out / np.maximum(bn, 1e-12), 0.0)
    for idx_bad in np.flatnonzero(bn[:, 0] <= 1e-4).tolist():
        b_out[idx_bad] = _safe_perp(t_h[idx_bad])

    n_orth = np.cross(b_out, t_h)
    nn = np.linalg.norm(n_orth, axis=1, keepdims=True)
    n_orth = np.where(nn > 1e-4, n_orth / np.maximum(nn, 1e-12), n_out)
    flip = (n_orth * rad).sum(axis=1, keepdims=True) < 0.0
    s_b[ks] = np.where(flip, -b_out, b_out)
    s_n[ks] = np.where(flip, -n_orth, n_orth)


def _compute_segment_frames(
    ctx: _RibbonCtx,
    residues: list[Residue],
    ca: np.ndarray,
    ca_guide: np.ndarray,
    runs: list[tuple[int, int, str]],
    sp: np.ndarray,
    s_t: np.ndarray,
    ss_arr: np.ndarray,
    s_ss_arr: np.ndarray,
    r0: np.ndarray,
    r1: np.ndarray,
    r_near: np.ndarray,
    frac: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute spline binormal ``s_b`` (ribbon width) and normal ``s_n`` (face normal)."""
    n = len(residues)
    tangents = np.zeros((n, 3), dtype=float)
    tangents[0] = _unit(ca_guide[1] - ca_guide[0])
    tangents[-1] = _unit(ca_guide[-1] - ca_guide[-2])
    for k in range(1, n - 1):
        tangents[k] = _unit(ca_guide[k + 1] - ca_guide[k - 1])

    co_vecs = np.zeros((n, 3), dtype=float)
    has_co = np.zeros(n, dtype=bool)
    for k, r in enumerate(residues):
        if "C" in r.atoms and "O" in r.atoms:
            co_raw = (r.atoms["O"] - r.atoms["C"]) @ ctx.rot.T
            co_n = float(np.linalg.norm(co_raw))
            if co_n > 1e-4:
                co_vecs[k] = co_raw / co_n
                has_co[k] = True

    n_res = np.zeros((n, 3), dtype=float)
    b_res = np.zeros((n, 3), dtype=float)

    for i0, i1, ss_code in runs:
        if ss_code == "E" and ctx.rep in ("cartoon", "cylinders"):
            prev_b: np.ndarray | None = None
            for k in range(i0, i1):
                if has_co[k]:
                    bv_raw = co_vecs[k] - float(np.dot(co_vecs[k], tangents[k])) * tangents[k]
                    if float(np.linalg.norm(bv_raw)) > 1e-4:
                        bv = _unit(bv_raw)
                    elif prev_b is not None:
                        pb = prev_b - float(np.dot(prev_b, tangents[k])) * tangents[k]
                        bv = _unit(pb) if float(np.linalg.norm(pb)) > 1e-4 else _safe_perp(tangents[k])
                    else:
                        bv = _safe_perp(tangents[k])
                elif prev_b is not None:
                    bv_raw = prev_b - float(np.dot(prev_b, tangents[k])) * tangents[k]
                    bv = _unit(bv_raw) if float(np.linalg.norm(bv_raw)) > 1e-4 else _safe_perp(tangents[k])
                else:
                    bv = _safe_perp(tangents[k])
                if prev_b is not None and float(np.dot(bv, prev_b)) < 0:
                    bv = -bv
                b_res[k] = bv
                n_res[k] = _unit(np.cross(bv, tangents[k]))
                prev_b = bv
            # Orient strand so primary viewer-facing side has n_z >= 0 (only genuine twists flip < 0)
            if float(n_res[i0:i1, 2].mean()) < 0.0:
                b_res[i0:i1] = -b_res[i0:i1]
                n_res[i0:i1] = -n_res[i0:i1]
        else:
            prev_b = (
                b_res[i0 - 1] if i0 > 0 and float(np.linalg.norm(b_res[i0 - 1])) > 0.1 else np.array([0.0, 1.0, 0.0])
            )
            for k in range(i0, i1):
                bv = prev_b - float(np.dot(prev_b, tangents[k])) * tangents[k]
                b_res[k] = _unit(bv) if float(np.linalg.norm(bv)) > 1e-4 else _safe_perp(tangents[k])
                n_res[k] = _unit(np.cross(b_res[k], tangents[k]))
                prev_b = b_res[k]

    same_ss = (ss_arr[r0] == ss_arr[r1])[:, None]
    b0, b1_raw = b_res[r0], b_res[r1]
    b1 = np.where((b0 * b1_raw).sum(axis=1, keepdims=True) >= 0.0, b1_raw, -b1_raw)
    n0, n1_raw = n_res[r0], n_res[r1]
    n1 = np.where((n0 * n1_raw).sum(axis=1, keepdims=True) >= 0.0, n1_raw, -n1_raw)
    f_col = frac[:, None]
    bv = np.where(same_ss, (1.0 - f_col) * b0 + f_col * b1, b_res[r_near])
    nv = np.where(same_ss, (1.0 - f_col) * n0 + f_col * n1, n_res[r_near])

    bv_orth = bv - (bv * s_t).sum(axis=1, keepdims=True) * s_t
    bv_n = np.linalg.norm(bv_orth, axis=1, keepdims=True)
    s_b = np.where(bv_n > 1e-4, bv_orth / np.maximum(bv_n, 1e-12), 0.0)
    for k_deg in np.flatnonzero(bv_n[:, 0] <= 1e-4).tolist():
        s_b[k_deg] = _safe_perp(s_t[k_deg])

    nv_orth = nv - (nv * s_t).sum(axis=1, keepdims=True) * s_t
    nv_n = np.linalg.norm(nv_orth, axis=1, keepdims=True)
    s_n = np.where(nv_n > 1e-4, nv_orth / np.maximum(nv_n, 1e-12), 0.0)
    bad_n = np.flatnonzero(nv_n[:, 0] <= 1e-4)
    if bad_n.size:
        cross_bn = np.cross(s_b[bad_n], s_t[bad_n])
        cn = np.linalg.norm(cross_bn, axis=1, keepdims=True)
        s_n[bad_n] = np.where(cn > 1e-12, cross_bn / np.maximum(cn, 1e-12), np.array([0.0, 0.0, 1.0]))

    if ctx.rep == "cartoon":
        for i0, i1, ss_code in runs:
            if ss_code == "H":
                _compute_helix_spline_frames(ca, i0, i1, sp, s_t, s_ss_arr, ctx.sub, s_b, s_n)

    return s_b, s_n


def _compute_ribbon_half_vecs(
    sp_2d: np.ndarray, s_b: np.ndarray, s_w: np.ndarray, s_ss: list[str], is_ribbon: np.ndarray, scale: float
) -> np.ndarray:
    """Project 3D ribbon half-widths to 2D with edge-on minimum width & sign continuity."""
    m = len(sp_2d)
    idx_m = np.arange(m)
    t2_1 = sp_2d[np.minimum(m - 1, idx_m + 1)] - sp_2d[np.maximum(0, idx_m - 1)]
    t2_1n = np.hypot(t2_1[:, 0], t2_1[:, 1])
    t2_3 = sp_2d[np.minimum(m - 1, idx_m + 3)] - sp_2d[np.maximum(0, idx_m - 3)]
    t2_3n = np.hypot(t2_3[:, 0], t2_3[:, 1])
    rib_hv_x = (scale * s_b[:, 0] * s_w).tolist()
    rib_hv_y = (-scale * s_b[:, 1] * s_w).tolist()
    sw_scale = (s_w * scale).tolist()
    t1x, t1y, t1n = t2_1[:, 0].tolist(), t2_1[:, 1].tolist(), t2_1n.tolist()
    t3x, t3y, t3n = t2_3[:, 0].tolist(), t2_3[:, 1].tolist(), t2_3n.tolist()
    is_rib_l = is_ribbon.tolist()

    hv_x, hv_y = [0.0] * m, [0.0] * m
    for k in range(m):
        if is_rib_l[k]:
            hx, hy = rib_hv_x[k], rib_hv_y[k]
            tx, ty, tn = (t1x[k], t1y[k], t1n[k]) if t1n[k] >= 1.0 else (t3x[k], t3y[k], t3n[k])
            px, py = (-ty / tn, tx / tn) if tn > 1e-4 else (1.0, 0.0)
            perp_proj = hx * px + hy * py
            min_hw = max((0.36 if s_ss[k] == "E" else 0.30) * sw_scale[k], 2.2)
            if abs(perp_proj) < min_hw:
                if k > 0 and is_rib_l[k - 1] and s_ss[k] == s_ss[k - 1]:
                    rx, ry = hv_x[k - 1], hv_y[k - 1]
                elif abs(perp_proj) > 1e-4:
                    rx, ry = hx, hy
                else:
                    rx, ry = px, py
                if px * rx + py * ry < 0.0:
                    px, py = -px, -py
                hx, hy = px * min_hw, py * min_hw
            elif k > 0 and is_rib_l[k - 1] and s_ss[k] == "E" and s_ss[k - 1] == "E":
                if hx * hv_x[k - 1] + hy * hv_y[k - 1] < 0.0:
                    hx, hy = -hx, -hy
            hv_x[k], hv_y[k] = hx, hy
        else:
            tx, ty, tn = (t1x[k], t1y[k], t1n[k]) if t1n[k] >= 1.5 else (t3x[k], t3y[k], t3n[k])
            if tn > 1e-4:
                px, py = -ty / tn, tx / tn
            elif k > 0:
                pn = max(math.hypot(hv_x[k - 1], hv_y[k - 1]), 1e-4)
                px, py = hv_x[k - 1] / pn, hv_y[k - 1] / pn
            else:
                px, py = 1.0, 0.0
            r_px = max(sw_scale[k], 1.5)
            hx, hy = px * r_px, py * r_px
            if k > 0 and hx * hv_x[k - 1] + hy * hv_y[k - 1] < 0.0:
                hx, hy = -hx, -hy
            hv_x[k], hv_y[k] = hx, hy
    return np.column_stack((hv_x, hv_y))


def _fmt_xy_tokens(pts: list[list[float]]) -> list[str]:
    """Format 2D ``[x, y]`` points as compact SVG coordinate pairs."""
    return [f"{round(x, 1) + 0.0:g} {round(y, 1) + 0.0:g}" for x, y in pts]


def _emit_ribbon_tiles(ctx: _RibbonCtx, tr: _SplineTrack) -> None:
    """Emit fine z-sorted ribbon/coil quad tiles for true 3D depth interleaving."""
    m = len(tr.sp)
    if m < 2:
        return
    light_2x, light_2y = _LIGHT_X, -_LIGHT_Y
    k = 0
    while k < m - 1:
        if tr.s_skip[k] or tr.in_arrow[k + 1] or tr.in_arrow[k]:
            k += 1
            continue
        k_end = min(m - 1, k + 2)
        face_k = bool(tr.s_n[k, 2] >= 0.0)
        rib_k = bool(tr.is_ribbon[k])
        hl_k = tr.s_hl[k]
        col_k = tr.s_col[k]
        while k_end > k + 1 and (
            tr.s_skip[k_end]
            or tr.in_arrow[k_end]
            or bool(tr.is_ribbon[k_end]) != rib_k
            or (rib_k and bool(tr.s_n[k_end, 2] >= 0.0) != face_k)
            or tr.s_hl[k_end] != hl_k
            or (hl_k and tr.s_col[k_end] != col_k)
        ):
            k_end -= 1
        if tr.s_skip[k_end]:
            k += 1
            continue

        sl = slice(k, k_end + 1)
        zs = tr.sp[sl, 2].tolist()
        ns = tr.s_n[sl].tolist()
        n_pts = len(zs)
        z_tile = sum(zs) / n_pts
        mnx = sum(v[0] for v in ns)
        mny = sum(v[1] for v in ns)
        mnz = sum(v[2] for v in ns)
        mn_len = math.sqrt(mnx * mnx + mny * mny + mnz * mnz)
        n_tile = (mnx / mn_len, mny / mn_len, mnz / mn_len) if mn_len > 1e-12 else (0.0, 0.0, 1.0)

        mid = (k + k_end) >> 1
        mid_rib = bool(tr.is_ribbon[mid])
        if mid_rib and tr.s_ss[mid] == "H" and n_tile[2] < 0.0:
            face_kind = "inner_helix"
        elif mid_rib and tr.s_ss[mid] == "E" and n_tile[2] < 0.0:
            face_kind = "flip_sheet"
        else:
            face_kind = "outer"

        base_hex = tr.s_col[mid]
        fill_col = ctx.fog(ctx.shade(base_hex, n_tile, face_kind=face_kind), z_tile)

        l_pts = tr.left_2d[sl].tolist()
        r_pts = tr.right_2d[sl].tolist()
        for j in range(n_pts - 1):
            if (r_pts[j][0] - l_pts[j][0]) * (r_pts[j + 1][0] - l_pts[j + 1][0]) + (r_pts[j][1] - l_pts[j][1]) * (
                r_pts[j + 1][1] - l_pts[j + 1][1]
            ) < 0.0:
                if not tr.is_ribbon[k + j] and tr.is_ribbon[k + j + 1]:
                    l_pts[j], r_pts[j] = r_pts[j], l_pts[j]
                else:
                    l_pts[j + 1 :], r_pts[j + 1 :] = r_pts[j + 1 :], l_pts[j + 1 :]

        lt, rt = _fmt_xy_tokens(l_pts), _fmt_xy_tokens(r_pts)
        d_fill = "M" + "L".join(lt) + "L" + "L".join(reversed(rt)) + "Z"
        tile_lines: list[str] = []
        if ctx.op_attr:
            tile_lines.append(f"  <g{ctx.op_attr}>")
        if ctx.is_translucent:
            tile_lines.append(f'  <path d="{d_fill}" fill="{fill_col}" stroke="none"/>')
        else:
            rf_cls = ctx.css_class("rf", "stroke-width:.65;stroke-linejoin:round")
            tile_lines.append(f'  <path d="{d_fill}" fill="{fill_col}" stroke="{fill_col}" class="{rf_cls}"/>')

        if not mid_rib and ctx.shading != "flat":
            hi_key = (base_hex, -4, 0.45)
            hi_cached = ctx.ramp_cache.get(hi_key)
            if hi_cached is None:
                hi_cached = [Color.from_hex(base_hex).lighten(strength=0.45).hex]
                ctx.ramp_cache[hi_key] = hi_cached
            hi_col = ctx.fog(hi_cached[0], z_tile)
            m_rel = n_pts >> 1
            wl, wr = (
                (0.28, 0.72)
                if (r_pts[m_rel][0] - l_pts[m_rel][0]) * light_2x + (r_pts[m_rel][1] - l_pts[m_rel][1]) * light_2y > 0.0
                else (0.72, 0.28)
            )
            lit = _fmt_xy_tokens(
                [[wl * lx + wr * rx, wl * ly + wr * ry] for (lx, ly), (rx, ry) in zip(l_pts, r_pts, strict=True)]
            )
            hi_w = max(float(tr.s_w[mid]) * ctx.scale * 0.40, 1.0)
            rh_cls = ctx.css_class("rh", "fill:none;stroke-linecap:round;opacity:.55")
            tile_lines.append(
                f'  <path d="M{"L".join(lit)}" stroke="{hi_col}" stroke-width="{hi_w:.2f}" class="{rh_cls}"/>'
            )

        if ctx.out_w > 0:
            out_col = ctx.fog(ctx.out_hex, z_tile)
            edge_w = ctx.out_w * (0.85 if not mid_rib else 1.0)
            ew_s = f"{edge_w:.2f}"
            re_cls = ctx.css_class(f"re{round(edge_w * 100)}", f"fill:none;stroke-linecap:round;stroke-width:{ew_s}")
            d_edges = "M" + "L".join(lt) + "M" + "L".join(rt)
            tile_lines.append(f'  <path d="{d_edges}" stroke="{out_col}" class="{re_cls}"/>')

        if not ctx.is_translucent and not mid_rib and 1 <= k < m - 1:
            p_prev = tr.sp_2d[k - 1].tolist()
            p_cur = tr.sp_2d[k].tolist()
            p_next = tr.sp_2d[min(m - 1, k + 1)].tolist()
            upx, upy = p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]
            unx, uny = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
            n_prev, n_next = math.hypot(upx, upy), math.hypot(unx, uny)
            if n_prev < 1.2 or n_next < 1.2 or (upx * unx + upy * uny) / (n_prev * n_next) < 0.72:
                r_j = max(float(tr.s_w[k]) * ctx.scale, 1.5)
                tile_lines.insert(
                    0,
                    f'  <circle cx="{fmt_coord(p_cur[0])}" cy="{fmt_coord(p_cur[1])}" '
                    f'r="{fmt_coord(r_j)}" fill="{fill_col}" stroke="none"/>',
                )
        if ctx.op_attr:
            tile_lines.append("  </g>")
        ctx.overlays.append((z_tile, tile_lines))
        k = k_end

    for end_k in (0, m - 1):
        if tr.s_skip[end_k] or tr.is_ribbon[end_k] or tr.in_arrow[end_k]:
            continue
        z_end = float(tr.sp[end_k, 2])
        r_cap = max(tr.s_w[end_k] * ctx.scale, 1.5)
        col_c = ctx.fog(ctx.shade(tr.s_col[end_k], tr.s_n[end_k]), z_end)
        stroke = (
            f' stroke="{ctx.fog(ctx.out_hex, z_end)}" stroke-width="{ctx.out_w * 0.85:.2f}"'
            if ctx.out_w > 0
            else ' stroke="none"'
        )
        ctx.overlays.append(
            (
                z_end - 0.01,
                [
                    f'  <circle cx="{fmt_coord(tr.sp_2d[end_k, 0])}" cy="{fmt_coord(tr.sp_2d[end_k, 1])}" '
                    f'r="{fmt_coord(r_cap)}" fill="{col_c}"{stroke}{ctx.op_attr}/>'
                ],
            )
        )


def _emit_beta_arrowheads(ctx: _RibbonCtx, tr: _SplineTrack, arrow_specs: list[tuple[int, int, str, bool]]) -> None:
    """Emit crisp barbed polygonal arrowheads at the C-terminal end of beta-strands."""
    for k_neck, k_tip, col_hex, has_exit in arrow_specs:
        z_arr = float(tr.sp[k_neck : k_tip + 1, 2].mean())
        if not ctx.is_translucent and has_exit and k_tip >= 2:
            col_exit = ctx.fog(ctx.shade(tr.s_col[k_tip], tr.s_n[k_tip]), z_arr)
            _emit_coil_bridge(
                ctx,
                tr.sp_2d[max(k_neck, k_tip - 2)],
                tr.sp_2d[k_tip],
                max(0.26 * ctx.scale, 1.5),
                col_exit,
                z_arr,
                z_arr - 0.05,
            )

        nk_l, nk_r = tr.left_2d[k_neck], tr.right_2d[k_neck]
        half_v = 0.5 * (nk_r - nk_l)
        t2 = tr.sp_2d[k_tip] - tr.sp_2d[k_neck]
        t2n = float(np.linalg.norm(t2))
        perp = np.array([-t2[1], t2[0]]) / t2n if t2n > 1e-4 else np.array([1.0, 0.0])
        if float(np.dot(half_v, perp)) < 0.0:
            perp = -perp
        hw_perp = abs(float(np.dot(half_v, perp)))
        hw = float(np.linalg.norm(half_v))
        min_barb_base = max(0.35 * tr.s_w[k_neck] * ctx.scale, 2.5)
        if hw_perp < min_barb_base or hw < 1e-4:
            barb_v = perp * min_barb_base * _BETA_ARROW_FLARE
        else:
            barb_v = half_v * _BETA_ARROW_FLARE
        ctr_neck = 0.5 * (nk_l + nk_r)
        arr_poly = np.array([nk_l, ctr_neck - barb_v, tr.sp_2d[k_tip], ctr_neck + barb_v, nk_r])

        n_arr = _unit(tr.s_n[k_neck : k_tip + 1].mean(axis=0))
        fill_col = ctx.fog(ctx.shade(col_hex, n_arr, face_kind="flip_sheet" if n_arr[2] < 0.0 else "outer"), z_arr)
        d_arr = _poly_d(arr_poly, closed=True)
        arr_lines: list[str] = []
        if ctx.op_attr:
            arr_lines.append(f"  <g{ctx.op_attr}>")
        if ctx.is_translucent:
            arr_lines.append(f'  <path d="{d_arr}" fill="{fill_col}" stroke="none"/>')
        else:
            arr_lines.append(
                f'  <path d="{d_arr}" fill="{fill_col}" stroke="{fill_col}" '
                f'stroke-width="0.65" stroke-linejoin="round"/>'
            )
        if ctx.out_w > 0:
            arr_lines.append(
                f'  <path d="{_poly_d(arr_poly, closed=False)}" fill="none" stroke="{ctx.fog(ctx.out_hex, z_arr)}" '
                f'stroke-width="{ctx.out_w:.2f}" stroke-linecap="round" stroke-linejoin="round"/>'
            )
        if ctx.op_attr:
            arr_lines.append("  </g>")
        ctx.overlays.append((z_arr + 0.05, arr_lines))


def _iter_contiguous_segments(
    res_list: list[Residue], ca_ch: np.ndarray
) -> Iterator[tuple[int, int, list[Residue], np.ndarray]]:
    """Split a chain into contiguous ``(start, end, residues, ca)`` runs at > 4.5 A C-alpha breaks."""
    n_ch = len(res_list)
    seg_start = 0
    for k in range(1, n_ch + 1):
        if k == n_ch or float(np.linalg.norm(ca_ch[k] - ca_ch[k - 1])) > 4.5:
            yield seg_start, k, res_list[seg_start:k], ca_ch[seg_start:k]
            seg_start = k


def _ss_runs(residues: list[Residue]) -> list[tuple[int, int, str]]:
    """Group consecutive residues with identical secondary-structure codes into ``(i0, i1, ss)`` runs."""
    n = len(residues)
    runs: list[tuple[int, int, str]] = []
    i = 0
    while i < n:
        ss_i = residues[i].ss
        j = i + 1
        while j < n and residues[j].ss == ss_i:
            j += 1
        runs.append((i, j, ss_i))
        i = j
    return runs


def _smooth_beta_guide(ca: np.ndarray, runs: list[tuple[int, int, str]], rep: str) -> np.ndarray:
    """Flatten beta-strand C-alpha zig-zag with a 1-2-1 filter for clean ribbon guide curves."""
    guide = ca.copy()
    if rep in ("cartoon", "cylinders"):
        for i0, i1, ss_code in runs:
            if ss_code == "E" and (i1 - i0) >= 3:
                for k in range(i0 + 1, i1 - 1):
                    guide[k] = 0.25 * ca[k - 1] + 0.50 * ca[k] + 0.25 * ca[k + 1]
    return guide


def _build_contiguous_segment(
    ctx: _RibbonCtx,
    residues: list[Residue],
    res_colors: list[str],
    ca: np.ndarray,
    res_hl: list[bool],
) -> None:
    """Build ribbon, cylinder, coil & arrowhead overlays for one contiguous chain segment."""
    n = len(residues)
    ss_list = [r.ss for r in residues]
    runs = _ss_runs(residues)

    skip_helix = np.zeros(n, dtype=bool)
    cyl_specs: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    if ctx.rep == "cylinders":
        for i0, i1, ss_code in runs:
            if ss_code == "H" and (i1 - i0) >= 5:
                p_start = ca[i0 : min(i0 + 4, i1)].mean(axis=0)
                p_end = ca[max(i0, i1 - 4) : i1].mean(axis=0)
                hl_cols = [res_colors[k] for k in range(i0, i1) if res_hl[k]]
                cyl_col = Counter(hl_cols).most_common(1)[0][0] if hl_cols else res_colors[(i0 + i1) // 2]
                _emit_helix_cylinder(ctx, p_start, p_end, 1.35, cyl_col)
                cyl_specs.append((i0, i1, p_start, p_end))
                skip_helix[i0:i1] = True

    ca_guide = _smooth_beta_guide(ca, runs, ctx.rep)

    sp = _centripetal_catmull_rom(ca_guide, sub=ctx.sub)
    m = len(sp)
    sp_2d = ctx.to_svg(sp)

    s_t = np.zeros((m, 3), dtype=float)
    s_t[0], s_t[-1] = _unit(sp[1] - sp[0]), _unit(sp[-1] - sp[-2])
    if m > 2:
        dt = sp[2:] - sp[:-2]
        dtn = np.linalg.norm(dt, axis=1, keepdims=True)
        s_t[1:-1] = np.where(dtn > 1e-12, dt / np.maximum(dtn, 1e-12), np.array([0.0, 0.0, 1.0]))

    rf = np.arange(m, dtype=float) / ctx.sub
    r0 = np.minimum(rf.astype(np.intp), n - 1)
    r1 = np.minimum(r0 + 1, n - 1)
    frac = rf - r0
    r_near = np.minimum((rf + 0.5).astype(np.intp), n - 1)
    r_near_list = r_near.tolist()

    ss_arr = np.array(ss_list)
    s_ss_arr = ss_arr[r_near]
    s_ss = s_ss_arr.tolist()
    s_hl = [res_hl[rn_k] for rn_k in r_near_list]
    s_skip = skip_helix[r_near]
    if ctx.continuous_color:
        res_col_objs = [Color.from_hex(c) for c in res_colors]
        s_col = [
            res_col_objs[i0_k].blend(res_col_objs[i1_k], f_k).hex
            if (i0_k != i1_k and not (res_hl[i0_k] or res_hl[i1_k]))
            else res_colors[rn_k]
            for i0_k, i1_k, rn_k, f_k in zip(r0.tolist(), r1.tolist(), r_near_list, frac.tolist(), strict=True)
        ]
    else:
        s_col = [res_colors[rn_k] for rn_k in r_near_list]

    s_b, s_n = _compute_segment_frames(
        ctx, residues, ca, ca_guide, runs, sp, s_t, ss_arr, s_ss_arr, r0, r1, r_near, frac
    )

    is_ribbon = np.zeros(m, dtype=bool)
    if ctx.rep == "tube":
        s_w = np.full(m, 0.42, dtype=float)
    else:
        is_h = (s_ss_arr == "H") & (ctx.rep == "cartoon")
        is_e = s_ss_arr == "E"
        is_ribbon = is_h | is_e
        s_w = np.where(is_h, 1.12, np.where(is_e, 0.96, 0.26))
        ker = np.array([0.08, 0.14, 0.18, 0.20, 0.18, 0.14, 0.08])
        s_w = np.convolve(np.pad(s_w, 3, mode="edge"), ker, mode="valid")

    arrow_specs: list[tuple[int, int, str, bool]] = []
    in_arrow = np.zeros(m, dtype=bool)
    if ctx.rep in ("cartoon", "cylinders"):
        for i0, i1, ss_code in runs:
            if ss_code == "E" and (i1 - i0) >= 3:
                has_exit = i1 < n
                k_tip = min(m - 1, (i1 - 1) * ctx.sub + (ctx.sub // 2 if has_exit else 0))
                arr_len = int((1.05 if (i1 - i0) <= 3 else 1.35) * ctx.sub)
                k_neck = max(i0 * ctx.sub + 2, k_tip - arr_len)
                if k_tip > k_neck + 1:
                    arrow_specs.append((k_neck, k_tip, res_colors[i1 - 1], has_exit))
                    in_arrow[k_neck + 1 : k_tip] = True
                    if has_exit:
                        is_ribbon[k_tip] = False
                        s_w[k_tip] = 0.26
                        if k_tip + 1 < m and not is_ribbon[k_tip + 1]:
                            s_w[k_tip + 1] = min(s_w[k_tip + 1], 0.30)

    half_vecs = _compute_ribbon_half_vecs(sp_2d, s_b, s_w, s_ss, is_ribbon, ctx.scale)
    tr = _SplineTrack(
        sp=sp,
        sp_2d=sp_2d,
        left_2d=sp_2d - half_vecs,
        right_2d=sp_2d + half_vecs,
        s_n=s_n,
        s_w=s_w,
        s_ss=s_ss,
        s_col=s_col,
        s_hl=s_hl,
        s_skip=s_skip,
        is_ribbon=is_ribbon,
        in_arrow=in_arrow,
    )
    _emit_ribbon_tiles(ctx, tr)

    for i0, i1, p_start, p_end in cyl_specs:
        entry_pairs: list[tuple[int, np.ndarray]] = []
        k_in = i0 * ctx.sub - 1
        while k_in >= max(0, i0 * ctx.sub - ctx.sub) and s_skip[k_in]:
            k_in -= 1
        if k_in >= max(0, i0 * ctx.sub - ctx.sub) and not s_skip[k_in]:
            entry_pairs.append((k_in, p_start))
        k_out = (i1 - 1) * ctx.sub + 1
        while k_out <= min(m - 1, (i1 - 1) * ctx.sub + ctx.sub) and s_skip[k_out]:
            k_out += 1
        if k_out <= min(m - 1, (i1 - 1) * ctx.sub + ctx.sub) and not s_skip[k_out]:
            entry_pairs.append((k_out, p_end))
        for k_conn, p_cap in entry_pairs:
            z_conn = 0.5 * float(sp[k_conn, 2] + p_cap[2])
            col_c = ctx.fog(ctx.shade(s_col[k_conn], s_n[k_conn]), z_conn)
            _emit_coil_bridge(
                ctx,
                sp_2d[k_conn],
                ctx.to_svg(p_cap),
                max(0.26 * ctx.scale, 1.5),
                col_c,
                z_conn,
                min(z_conn, float(p_cap[2]) - 0.08),
            )

    _emit_beta_arrowheads(ctx, tr, arrow_specs)


def protein_ribbon_anchors(protein: ProteinData, style: str = "cartoon") -> dict[tuple[str, int, str], np.ndarray]:
    """Return unposed 3D ribbon centerline anchor points per residue key.

    Matches the flattened beta-strand guide points and helix cylinder axes drawn by
    :func:`protein_ribbon_overlays` so sidechain tubes connect seamlessly to the cartoon.
    """
    anchors: dict[tuple[str, int, str], np.ndarray] = {}
    for raw_res_list in protein.chains.values():
        res_list = [r for r in raw_res_list if r.ca is not None]
        if not res_list:
            continue
        ca_ch = np.array([r.ca for r in res_list], dtype=float)
        for _s, _e, seg_res, ca in _iter_contiguous_segments(res_list, ca_ch):
            runs = _ss_runs(seg_res)
            guide = _smooth_beta_guide(ca, runs, style)
            if style == "cylinders":
                for i0, i1, ss_code in runs:
                    if ss_code == "H" and (i1 - i0) >= 5:
                        p0 = ca[i0 : i0 + 4].mean(axis=0)
                        p1 = ca[i1 - 4 : i1].mean(axis=0)
                        axis = p1 - p0
                        length_3d = float(np.linalg.norm(axis))
                        if length_3d > 1e-4:
                            u = axis / length_3d
                            for idx in range(i0, i1):
                                t = min(max(float(np.dot(ca[idx] - p0, u)), 0.0), length_3d)
                                guide[idx] = p0 + t * u
                        else:
                            guide[i0:i1] = p0
            for r, pt in zip(seg_res, guide, strict=True):
                anchors[r.key] = pt
    return anchors


def protein_chain_colors(protein: ProteinData, cfg: RenderConfig) -> tuple[str, ...]:
    """Return resolved per-chain hex colours for categorical chain colouring (ribbons & ``--surf-color chain``)."""
    n_chains = max(len(protein.chains), 1)
    plan = _prepare_color_plan(cfg.protein_color, n_chains, cfg.cmap_palette, cfg.protein_colors)
    if plan.custom_chain_parts is not None:
        return tuple(plan.custom_chain_parts[i % len(plan.custom_chain_parts)] for i in range(n_chains))
    if plan.chain_palette:
        return tuple(plan.chain_palette[i % len(plan.chain_palette)] for i in range(n_chains))
    if cfg.protein_colors:
        resolved = [resolve_color(c.strip()) for c in cfg.protein_colors if c and c.strip()]
        if resolved:
            return tuple(resolved[i % len(resolved)] for i in range(n_chains))
    canon_pal = resolve_protein_palette(cfg.cmap_palette) if cfg.cmap_palette else None
    pal = discrete_palette(canon_pal or cfg.cmap_palette, n_chains)
    return tuple(pal[i % len(pal)] for i in range(n_chains))


def protein_residue_colors(
    protein: ProteinData,
    color_spec: str = "auto",
    palette_name: str | None = None,
    *,
    protein_colors: list[str] | None = None,
) -> dict[tuple[str, int, str], str]:
    """Return the resolved base hex colour for every residue on the protein ribbon."""
    n_chains = max(len(protein.chains), 1)
    plan = _prepare_color_plan(color_spec, n_chains, palette_name, protein_colors, protein=protein)
    out: dict[tuple[str, int, str], str] = {}
    for ci, raw_res_list in enumerate(protein.chains.values()):
        res_list = [r for r in raw_res_list if r.ca is not None]
        n_ch = len(res_list)
        for idx, r in enumerate(res_list):
            out[r.key] = plan.color_for(r, idx, n_ch, ci)
    return out


# ---------------------------------------------------------------------------
# Public entry point for renderer.py's depth-interleaved overlay queue
# ---------------------------------------------------------------------------


def protein_ribbon_overlays(
    protein: ProteinData,
    pose: RigidTransform | None,
    cfg: RenderConfig,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    fog_col: Color,
    svg_defs: list[str],
    *,
    z_bounds: tuple[float, float] | None = None,
) -> list[tuple[float, list[str]]]:
    """Build z-sorted ``(z_depth, svg_lines)`` ribbon overlays for ``renderer.py``."""
    eff_opacity = effective_protein_opacity(cfg)
    if eff_opacity <= 0.0:
        return []
    ca_raw = protein.all_ca_positions()
    if len(ca_raw) < 2:
        return []
    if z_bounds is not None:
        z_max, z_span = z_bounds[0], max(z_bounds[1], 1e-4)
    else:
        ca_all = transform_protein_points(ca_raw, pose)
        z_max = float(ca_all[:, 2].max())
        z_span = max(float(z_max - ca_all[:, 2].min()), 1e-4)

    n_chains = max(len(protein.chains), 1)
    plan = _prepare_color_plan(cfg.protein_color, n_chains, cfg.cmap_palette, cfg.protein_colors, protein=protein)

    canvas_scale = min(canvas_w, canvas_h) / 800.0
    raw_out_w = (
        float(cfg.protein_outline_width) if cfg.protein_outline_width is not None else DEFAULT_PROTEIN_OUTLINE_WIDTH
    )
    out_hex = resolve_color(cfg.protein_outline_color)
    hl_map: dict[tuple[str, int, str], str] = {
        rk: group.color for group in cfg.highlight_groups for rk in group.residue_keys
    }

    n_tot_res = protein.n_residues
    sub = 8 if n_tot_res <= 350 else (6 if n_tot_res <= 900 else 4)

    def to_svg(pt: np.ndarray) -> np.ndarray:
        if pt.ndim == 2:
            return np.column_stack((canvas_w / 2.0 + scale * (pt[:, 0] - cx), canvas_h / 2.0 - scale * (pt[:, 1] - cy)))
        return np.array([canvas_w / 2.0 + scale * (float(pt[0]) - cx), canvas_h / 2.0 - scale * (float(pt[1]) - cy)])

    ctx = _RibbonCtx(
        cfg=cfg,
        rot=pose.rotation if pose is not None else np.eye(3, dtype=float),
        rep=cfg.protein_style or "cartoon",
        shading="flat"
        if (cfg.surface_gradient_strength <= 0 or cfg.surface_style in ("flat", "creased"))
        else "banded",
        opacity=eff_opacity,
        continuous_color=plan.mode in ("rainbow", "bfactor"),
        to_svg=to_svg,
        scale=scale,
        z_max=z_max,
        z_span=z_span,
        fog_col=fog_col,
        out_w=raw_out_w * canvas_scale,
        out_hex=out_hex,
        sub=sub,
    )

    for ci, raw_res_list in enumerate(protein.chains.values()):
        res_list = [r for r in raw_res_list if r.ca is not None]
        n_ch = len(res_list)
        if n_ch < 2:
            continue
        res_colors = [hl_map.get(r.key) or plan.color_for(r, idx, n_ch, ci) for idx, r in enumerate(res_list)]
        res_hl = [r.key in hl_map for r in res_list]
        ca_ch = transform_protein_points(np.array([r.ca for r in res_list], dtype=float), pose)
        for seg_s, seg_e, seg_res, seg_ca in _iter_contiguous_segments(res_list, ca_ch):
            if len(seg_res) >= 2:
                _build_contiguous_segment(ctx, seg_res, res_colors[seg_s:seg_e], seg_ca, res_hl[seg_s:seg_e])

    if ctx.style_rules:
        css = "".join(f".{k}{{{v}}}" for k, v in ctx.style_rules.items())
        ctx.defs.insert(0, f"    <style>{css}</style>")
    if ctx.defs:
        svg_defs.extend(["  <defs>", *ctx.defs, "  </defs>"])

    return ctx.overlays


# ---------------------------------------------------------------------------
# Renderer integration helpers (keeps renderer.py thin & protein-agnostic)
# ---------------------------------------------------------------------------


def build_protein_overlays(
    cfg: RenderConfig,
    state: SceneState,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    fog_col: Color,
    svg_defs: list[str],
    *,
    z_bounds: tuple[float, float] | None = None,
) -> list[tuple[float, list[str]]]:
    """Build depth-sortable SVG overlay items for the primary protein and any overlaid proteins."""
    items: list[tuple[float, list[str]]] = []
    if state.protein_data is not None:
        items.extend(
            protein_ribbon_overlays(
                state.protein_data,
                state.protein_pose,
                cfg,
                scale,
                cx,
                cy,
                canvas_w,
                canvas_h,
                fog_col,
                svg_defs,
                z_bounds=z_bounds,
            )
        )
    for ov_idx, (ov_prot, ov_pose, ov_spec) in enumerate(state.overlay_proteins):
        ov_src = ov_spec.config
        ov_style = ov_src.protein_style if ov_src is not None else cfg.protein_style
        ov_outline_w = ov_src.protein_outline_width if ov_src is not None else cfg.protein_outline_width
        ov_outline_c = ov_src.protein_outline_color if ov_src is not None else cfg.protein_outline_color
        ov_opacity = (
            ov_spec.opacity
            if ov_spec.opacity is not None
            else (ov_src.protein_opacity if ov_src is not None else cfg.protein_opacity)
        )
        ov_color = ov_spec.color or cfg.protein_color
        ov_colors = (
            ov_src.protein_colors if ov_src is not None else (None if ov_spec.color is not None else cfg.protein_colors)
        )
        if (
            ov_colors is not None
            and len(ov_colors) < 3
            and (ov_color.strip().lower() == "ss" or (ov_color.strip().lower() == "auto" and len(ov_prot.chains) <= 1))
        ):
            ov_colors = None
        ov_cfg = replace(
            cfg,
            protein_style=ov_style,
            protein_color=ov_color,
            protein_colors=ov_colors,
            protein_opacity=ov_opacity,
            protein_outline_width=ov_outline_w,
            protein_outline_color=ov_outline_c,
            cmap_palette=ov_src.cmap_palette if ov_src is not None else cfg.cmap_palette,
            surface_style=ov_src.surface_style if ov_src is not None else cfg.surface_style,
            surface_bands=ov_src.surface_bands if ov_src is not None else cfg.surface_bands,
            surface_gradient_strength=(
                ov_src.surface_gradient_strength if ov_src is not None else cfg.surface_gradient_strength
            ),
            hue_shift_factor=ov_src.hue_shift_factor if ov_src is not None else cfg.hue_shift_factor,
            light_shift_factor=ov_src.light_shift_factor if ov_src is not None else cfg.light_shift_factor,
            saturation_shift_factor=(
                ov_src.saturation_shift_factor if ov_src is not None else cfg.saturation_shift_factor
            ),
            highlight_groups=[],
        )
        ov_items = protein_ribbon_overlays(
            ov_prot,
            ov_pose,
            ov_cfg,
            scale,
            cx,
            cy,
            canvas_w,
            canvas_h,
            fog_col,
            svg_defs,
            z_bounds=z_bounds,
        )
        # Small ribbon-scale sort bias prevents zebra-striping on coincident helices/strands
        # while preserving true 3D crossings wherever conformations genuinely diverge (>1.0 A).
        z_bias = 1.0 * (ov_idx + 1)
        items.extend((z - z_bias, lines) for z, lines in ov_items)
    return items


def protein_pocket_labels_svg(
    cfg: RenderConfig,
    state: SceneState,
    graph: nx.Graph,
    scale: float,
    cx: float,
    cy: float,
    canvas_w: int,
    canvas_h: int,
    fs_label: float,
    *,
    project_fn: Callable[[np.ndarray, float, float, float, float, float], tuple[float, float]],
    text_fn: Callable[..., str],
) -> list[str]:
    """Emit radially nudged, overlap-resolved, haloed SVG residue callouts for pocket side chains."""
    if state.protein_data is None or not cfg.protein_pocket_labels or not state.protein_data.pocket_labels:
        return []
    lbl_pts = transform_protein_points(
        np.array([lbl.position for lbl in state.protein_data.pocket_labels], dtype=float), state.protein_pose
    )
    canvas_scale = min(canvas_w, canvas_h) / 800.0
    lbl_fs = max(11.0 * canvas_scale, min(14.0 * canvas_scale, fs_label * 1.10))
    ref_ids = list(state.protein_data.active_focus_nodes())
    if ref_ids:
        ref_2d = np.array(
            [
                project_fn(np.asarray(graph.nodes[nid]["position"], dtype=float), scale, cx, cy, canvas_w, canvas_h)
                for nid in ref_ids
                if nid in graph
            ],
            dtype=float,
        )
        site_ctr = ref_2d.mean(axis=0) if len(ref_2d) else np.array([canvas_w / 2.0, canvas_h / 2.0])
    else:
        site_ctr = np.array([canvas_w / 2.0, canvas_h / 2.0])

    placed: list[list[float]] = []
    texts: list[str] = []
    edge_pad = 8.0 * canvas_scale
    for pt, text in zip(lbl_pts, (lbl.text for lbl in state.protein_data.pocket_labels), strict=True):
        lx, ly = project_fn(pt, scale, cx, cy, canvas_w, canvas_h)
        if not (edge_pad <= lx <= canvas_w - edge_pad and edge_pad <= ly <= canvas_h - edge_pad):
            continue
        dv = np.array([lx - site_ctr[0], ly - site_ctr[1]], dtype=float)
        dn = float(np.linalg.norm(dv))
        ux, uy = (dv[0] / dn, dv[1] / dn) if dn > 1e-3 else (0.7, -0.7)
        placed.append([lx + ux * 16.0 * canvas_scale, ly + uy * 14.0 * canvas_scale])
        texts.append(text)

    # Fast pairwise label-box repulsion so publication residue callouts never overlap
    pad_x = lbl_fs * 3.8
    pad_y = lbl_fs * 1.45
    for _ in range(14):
        moved = False
        for i_l in range(len(placed)):
            for j_l in range(i_l + 1, len(placed)):
                dx = placed[j_l][0] - placed[i_l][0]
                dy = placed[j_l][1] - placed[i_l][1]
                if abs(dx) < pad_x and abs(dy) < pad_y:
                    push_y = 0.5 * (pad_y - abs(dy)) * (1.0 if dy >= 0 else -1.0)
                    push_x = 0.25 * (pad_x - abs(dx)) * (1.0 if dx >= 0 else -1.0)
                    placed[i_l][0] -= push_x
                    placed[j_l][0] += push_x
                    placed[i_l][1] -= push_y
                    placed[j_l][1] += push_y
                    moved = True
        if not moved:
            break

    margin_x = max(28.0 * canvas_scale, lbl_fs * 2.4)
    margin_y = max(14.0 * canvas_scale, lbl_fs * 1.2)
    out: list[str] = []
    for (lx, ly), text in zip(placed, texts, strict=True):
        clx = max(margin_x, min(canvas_w - margin_x, lx))
        cly = max(margin_y, min(canvas_h - margin_y, ly))
        out.append(text_fn(clx, cly, text, lbl_fs, cfg.label_color, halo=True))
    return out
