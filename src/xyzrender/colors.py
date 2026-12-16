"""CPK colors, Color type, and fog blending for xyzrender."""

from __future__ import annotations

import colorsys
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, overload

import numpy as np

from xyzrender.types import ElementStyle, RenderConfig

if TYPE_CHECKING:
    from collections.abc import Sequence

# ---------------------------------------------------------------------------
# Color type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Color:
    """RGB color (0-255).

    Examples
    --------
    >>> Color(255, 0, 0).hex
    '#ff0000'
    >>> Color(100, 100, 100).blend(Color(200, 200, 200), 0.5)
    Color(r=150, g=150, b=150)
    """

    r: int
    g: int
    b: int

    # ---------- conversions ----------

    def to_hls(self) -> tuple[float, float, float]:
        """Convert to (hue 0-360, lightness 0-1, saturation 0-1)."""
        r, g, b = self.r / 255, self.g / 255, self.b / 255
        h_val, l_val, s_val = colorsys.rgb_to_hls(r, g, b)
        return h_val * 360, l_val, s_val

    @staticmethod
    def from_hls(h_val: float, l_val: float, s_val: float) -> "Color":
        """Create from (hue 0-360, lightness 0-1, saturation 0-1)."""
        r, g, b = colorsys.hls_to_rgb((h_val % 360) / 360, l_val, s_val)
        return Color(int(r * 255), int(g * 255), int(b * 255))

    @property
    def hex(self) -> str:
        """CSS hex string."""
        return f"#{self.r:02x}{self.g:02x}{self.b:02x}"

    def blend(self, other: Color, t: float) -> Color:
        """Lerp toward ``other`` by ``t`` (0=self, 1=other), clamped to 0-255."""
        return Color(
            min(255, max(0, int(self.r + t * (other.r - self.r)))),
            min(255, max(0, int(self.g + t * (other.g - self.g)))),
            min(255, max(0, int(self.b + t * (other.b - self.b)))),
        )

    def darken(
        self,
        strength: float = 1.0,
        hue_shift_factor: float = 0.2,
        light_shift_factor: float = 0.2,
        saturation_shift_factor: float = 0.2,
    ) -> "Color":
        """Darken toward blue, scaled by *strength*."""
        h_val, l_val, s_val = self.to_hls()

        # decrease lightness
        new_l = l_val * (1 - light_shift_factor * strength * 3)
        new_l = max(0.0, min(1.0, new_l))

        # hue shift toward blue (240°)
        d = ((240 - h_val + 180) % 360) - 180
        new_h = (h_val + d * hue_shift_factor * strength) % 360

        # increase saturation
        new_s = s_val + (1 - s_val) * saturation_shift_factor * strength
        new_s = max(0.0, min(1.0, new_s))

        return Color.from_hls(new_h, new_l, new_s)

    def lighten(
        self,
        strength: float = 1.0,
        hue_shift_factor: float = 0.2,
        light_shift_factor: float = 0.2,
        saturation_shift_factor: float = 0.2,
    ) -> "Color":
        """Lighten toward yellow, scaled by *strength*."""
        h_val, l_val, s_val = self.to_hls()

        # increase lightness
        new_l = l_val + light_shift_factor * strength * (1 - l_val)
        new_l = max(0.0, min(1.0, new_l))

        # hue shift toward yellow (60°)
        d = ((60 - h_val + 180) % 360) - 180  # shortest direction
        new_h = (h_val + d * hue_shift_factor * strength) % 360

        # decrease saturation
        new_s = s_val * (1 - saturation_shift_factor * strength)
        new_s = max(0.0, min(1.0, new_s))

        return Color.from_hls(new_h, new_l, new_s)

    @classmethod
    def from_hex(cls, hex_str: str) -> Color:
        """From ``'#ff0000'`` or ``'ff0000'``.

        Examples
        --------
        >>> Color.from_hex("#ff0000")
        Color(r=255, g=0, b=0)
        """
        h = hex_str.lstrip("#")
        return cls(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    @classmethod
    def from_str(cls, color: str) -> Color:
        """From hex (``'#ff0000'``) or CSS4 name (``'red'``).

        Examples
        --------
        >>> Color.from_str("#ff0000")
        Color(r=255, g=0, b=0)
        """
        return _parse_color_str(color)

    @classmethod
    def from_int(cls, value: int) -> Color:
        """From ``0xff0000``.

        Examples
        --------
        >>> Color.from_int(0xFF0000)
        Color(r=255, g=0, b=0)
        """
        return cls((value >> 16) & 0xFF, (value >> 8) & 0xFF, value & 0xFF)


# ---------------------------------------------------------------------------
# Named color resolution
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1024)
def _parse_color_str(color: str) -> Color:
    """Parse and cache a hex or CSS4 color string for ``Color.from_str`` and ``blend_fog``."""
    return Color.from_hex(resolve_color(color))


@lru_cache(maxsize=1)
def _load_named_colors() -> dict[str, str]:
    """Load CSS4 named colors from bundled JSON (cached on first call)."""
    path = Path(__file__).parent / "presets" / "named_colors.json"
    with path.open() as f:
        return json.load(f)


def resolve_color(color: str) -> str:
    """Resolve hex (``'#FF0000'``) or CSS4 name (``'red'``) to ``'#rrggbb'``.

    Examples
    --------
    >>> resolve_color("#FF0000")
    '#ff0000'
    >>> resolve_color("FF0000")
    '#ff0000'
    >>> resolve_color("red")
    '#ff0000'
    """
    s = color.strip()
    h = s.lstrip("#")
    # Fast path: already a 6-digit hex string
    if len(h) == 6 and all(c in "0123456789abcdefABCDEF" for c in h):
        return f"#{h.lower()}"
    # Named color lookup
    named = _load_named_colors()
    key = s.lower()
    if key in named:
        return named[key]
    msg = f"Unknown color {color!r}. Use hex (#rrggbb) or a named color (e.g. 'steelblue')."
    raise ValueError(msg)


WHITE = Color(255, 255, 255)

# CPK colors by atomic number (from xyz2svg). Index 0 unused.
_CPK: list[int] = [
    0x999999,
    0xFFFFFF, 0xD9FFFF,                                                         # H, He
    0xCC80FF, 0xC2FF00, 0xFFB5B5, 0x909090, 0x3050F8, 0xFF0D0D, 0x90E050, 0xB3E3F5,  # Li-Ne
    0xAB5CF2, 0x8AFF00, 0xBFA6A6, 0xF0C8A0, 0xFF8000, 0xFFFF30, 0x1FF01F, 0x80D1E3,  # Na-Ar
    0x8F40D4, 0x3DFF00, 0xE6E6E6, 0xBFC2C7, 0xA6A6AB, 0x8A99C7, 0x9C7AC7, 0xE06633, 0xF090A0, 0x50D050,  # K-Ni
    0xC88033, 0x7D80B0, 0xC28F8F, 0x668F8F, 0xBD80E3, 0xFFA100, 0xA62929, 0x5CB8D1,  # Cu-Kr
    0x702EB0, 0x00FF00, 0x94FFFF, 0x94E0E0, 0x73C2C9, 0x54B5B5, 0x3B9E9E, 0x248F8F, 0x0A7D8C, 0x006985,  # Rb-Pd
    0xC0C0C0, 0xFFD98F, 0xA67573, 0x668080, 0x9E63B5, 0xD47A00, 0x940094, 0x429EB0,  # Ag-Xe
    0x57178F, 0x00C900, 0x70D4FF, 0xFFFFC7, 0xD9FFC7, 0xC7FFC7, 0xA3FFC7, 0x8FFFC7, 0x61FFC7,  # Cs-Eu
    0x45FFC7, 0x30FFC7, 0x1FFFC7, 0x00FF9C, 0x00E675, 0x00D452, 0x00BF38,  # Gd-Yb
    0x00AB24, 0x4DC2FF, 0x4DA6FF, 0x2194D6, 0x267DAB, 0x266696, 0x175487, 0xD0D0E0,  # Lu-Pt
    0xFFD123, 0xB8B8D0, 0xA6544D, 0x575961, 0x9E4FB5, 0xAB5C00, 0x754F45, 0x428296,  # Au-Rn
    0x420066, 0x007D00, 0x70ABFA, 0x00BAFF, 0x00A1FF, 0x008FFF, 0x0080FF, 0x006BFF, 0x545CF2,  # Fr-Am
    0x785CE3, 0x8A4FE3, 0xA136D4, 0xB31FD4, 0xB31FBA, 0xB30DA6, 0xBD0D87, 0xC70066, 0xCC0059, 0xA0A0A0,
] + [0xA0A0A0] * 14  # fmt: skip

_DEFAULT_COLOR = 0xA0A0A0
_CENTROID_COLOR = 0x008080  # teal for NCI pi-system centroids


def get_color(atomic_number: int, overrides: dict[str, str] | None = None) -> Color:
    """Get element color by atomic number, with optional per-element overrides.

    Atomic number 0 is used for NCI pi-system centroid dummy nodes.
    """
    if overrides:
        from xyzgraph import DATA

        sym = DATA.n2s.get(atomic_number, 0)
        if sym in overrides:
            return Color.from_str(overrides[sym])
    if atomic_number == 0:
        return Color.from_int(_CENTROID_COLOR)
    if 0 < atomic_number < len(_CPK):
        return Color.from_int(_CPK[atomic_number])
    return Color.from_int(_DEFAULT_COLOR)


def get_gradient_colors(
    color: Color,
    config: RenderConfig | ElementStyle | None = None,
    strength: float = 1.0,
    *,
    chroma_weight: float = 1.0,
) -> tuple[Color, Color, Color]:
    """Compute gradient triplet from a base color: (lighter center, base, darker edge).

    *strength* scales the lighten/darken shift (see ``atom_gradient_strength``,
    ``bond_gradient_strength``, ``vdw_gradient_strength``).
    *chroma_weight* scales hue/saturation shifts without changing lightness.
    """
    cfg = config or RenderConfig()
    shifts = {
        "hue_shift_factor": cfg.hue_shift_factor * chroma_weight,
        "light_shift_factor": cfg.light_shift_factor,
        "saturation_shift_factor": cfg.saturation_shift_factor * chroma_weight,
    }
    return (
        color.lighten(strength=strength, **shifts),
        color,
        color.darken(strength=strength, **shifts),
    )


_BAND_MAX_BASE_LIGHTNESS = 0.88  # leave room for highlights on near-white atoms
_BAND_MAX_HIGHLIGHT_LIGHTNESS = 0.98


def get_band_colors(
    color: Color, cfg: RenderConfig | ElementStyle, strength: float, *, bands: int | None = None
) -> list[Color]:
    """Sample a light-focused profile using the shared warm/cool colour shifts."""
    n_bands = cfg.gradient_bands if bands is None else bands
    if strength == 0:
        return [color] * n_bands
    hue, lightness, saturation = color.to_hls()
    # Reserve highlight headroom on pale bases, scaled by the requested contrast.
    contrast = max(0.0, cfg.light_shift_factor * strength)
    limit = 1 - min(1 - _BAND_MAX_BASE_LIGHTNESS, contrast)
    if lightness > limit:
        color = Color.from_hls(hue, limit, saturation)
        _, lightness, _ = color.to_hls()
    saturation_weight = min(1.0, max(0.0, (saturation - 0.05) / 0.15))
    hi, _, lo = get_gradient_colors(color, cfg, strength, chroma_weight=saturation_weight)
    # Lift lightness without amplifying the warm hue/saturation shifts.
    hi_hue, hi_lightness, hi_saturation = hi.to_hls()
    ceiling = 1 - min(1 - _BAND_MAX_HIGHLIGHT_LIGHTNESS, contrast)
    hi = Color.from_hls(hi_hue, min(ceiling, max(hi_lightness, lightness + 1.5 * contrast)), hi_saturation)
    lo = color.blend(lo, 0.30)
    shades = []
    for index in range(n_bands):
        t = (index + 0.5) / n_bands
        shades.append(hi.blend(color, t / 0.4) if t <= 0.4 else color.blend(lo, (t - 0.4) / 0.6))
    return shades


FOG_NEAR = 1.0  # Å of depth before fog kicks in
_MAX_FOG = 0.70  # deepest primitives keep at least 30% of their own colour
_FOG_MIN_DELTA_E = 10.0  # ...and never come within this much CIELAB ΔE of the background

# ---------------------------------------------------------------------------
# Colormap palettes
# ---------------------------------------------------------------------------

PALETTES: dict[str, list[Color]] = {
    "viridis": [
        Color.from_str("#440154"),
        Color.from_str("#31688e"),
        Color.from_str("#35b779"),
        Color.from_str("#90d743"),
        Color.from_str("#fde725"),
    ],
    "plasma": [
        Color.from_str("#0d0887"),
        Color.from_str("#7e03a8"),
        Color.from_str("#cc4778"),
        Color.from_str("#f89441"),
        Color.from_str("#f0f921"),
    ],
    "white_reverse_plasma": [
        Color.from_str("#ffffff"),
        Color.from_str("#f0f921"),
        Color.from_str("#cc4778"),
        Color.from_str("#7e03a8"),
        Color.from_str("#0d0887"),
    ],
    "spectral": [
        Color.from_str("#9e0142"),
        Color.from_str("#d53e4f"),
        Color.from_str("#f46d43"),
        Color.from_str("#fdae61"),
        Color.from_str("#abdda4"),
        Color.from_str("#45aba3"),
        Color.from_str("#3288bd"),
    ],
    "coolwarm": [
        Color.from_str("#b40426"),
        Color.from_str("#e8836b"),
        Color.from_str("#d2d2d2"),
        Color.from_str("#7c9fed"),
        Color.from_str("#3b4cc0"),
    ],
    "RdBu": [
        Color.from_str("#67001f"),
        Color.from_str("#d6604d"),
        Color.from_str("#f7f7f7"),
        Color.from_str("#4393c3"),
        Color.from_str("#053061"),
    ],
    "rainbow": [
        Color.from_str("maroon"),
        Color.from_str("peru"),
        Color.from_str("darkseagreen"),
        Color.from_str("steelblue"),
        Color.from_str("midnightblue"),
    ],
    "managua": [
        Color.from_str("#ffcf67"),
        Color.from_str("#cc824d"),
        Color.from_str("#92463b"),
        Color.from_str("#572949"),
        Color.from_str("#4e5593"),
        Color.from_str("#6498ce"),
        Color.from_str("#81e7ff"),
    ],
    "bam": [
        Color.from_str("#65024b"),
        Color.from_str("#b5539c"),
        Color.from_str("#e4aed6"),
        Color.from_str("#f6f1f0"),
        Color.from_str("#c1daa2"),
        Color.from_str("#5e903d"),
        Color.from_str("#0d4c00"),
    ],
    "vik": [
        Color.from_str("#590008"),
        Color.from_str("#a94512"),
        Color.from_str("#d39774"),
        Color.from_str("#ece5e0"),
        Color.from_str("#70a8c4"),
        Color.from_str("#06548b"),
        Color.from_str("#001261"),
    ],
    "roma": [
        Color.from_str("#7d1700"),
        Color.from_str("#a5681f"),
        Color.from_str("#c8b455"),
        Color.from_str("#c0eac3"),
        Color.from_str("#5dc1d3"),
        Color.from_str("#287ab8"),
        Color.from_str("#023198"),
    ],
    "batlow": [
        Color.from_str("#faccfb"),
        Color.from_str("#fdac9e"),
        Color.from_str("#d39443"),
        Color.from_str("#838231"),
        Color.from_str("#3c6d56"),
        Color.from_str("#144d62"),
        Color.from_str("#011a59"),
    ],
    "nci": [
        Color.from_str("midnightblue"),  # strong attractive (H-bond)
        Color.from_str("limegreen"),  # weak / vdW contact
        Color.from_str("maroon"),  # steric repulsion
    ],
}

PALETTE_NAMES: list[str] = list(PALETTES)

DEFAULT_CMAP_PALETTE = "viridis"
DEFAULT_ESP_PALETTE = "rainbow"
DEFAULT_ENSEMBLE_PALETTE = "spectral"


def palette_color(name: str, t: float) -> Color:
    """Sample a single point ``t ∈ [0, 1]`` from a named palette."""
    stops = PALETTES[name]
    t = max(0.0, min(1.0, float(t)))
    n_segs = len(stops) - 1
    seg = min(int(t * n_segs), n_segs - 1)
    return stops[seg].blend(stops[seg + 1], t * n_segs - seg)


def sample_palette(name: str, n: int, *, pad: float = 0.0) -> list[str]:
    """Sample *n* evenly-spaced hex colours from a named palette.

    Set *pad* (e.g. ``0.08``) to avoid near-black or pure-white endpoints when
    sampling continuous colormaps for discrete categorical elements.
    """
    if n <= 1:
        return [palette_color(name, 0.5).hex]
    lo = max(0.0, min(0.45, pad))
    hi = 1.0 - lo
    return [palette_color(name, lo + (hi - lo) * i / (n - 1)).hex for i in range(n)]


# Curated default categorical palette for discrete structural groups (rings,
# chains, secondary structures, MOF linkers, host/guest components).  Balanced
# luminance and chroma so colour-theory shading (warm highlight / cool shadow)
# stays legible across all entries.
CATEGORICAL_PALETTE: tuple[str, ...] = (
    "#3b6ea5",  # steel blue
    "#c44e52",  # terracotta red
    "#3a9a7e",  # sage teal
    "#7a68a6",  # muted plum
    "#cc9933",  # ochre gold
    "#488fa3",  # slate cyan
    "#d4745a",  # coral
    "#6d8f4a",  # olive moss
)

# Standard published AlphaFold pLDDT confidence tiers (>90, >70, >50, <=50).
PLDDT_COLORS: tuple[tuple[float, str], ...] = (
    (90.0, "#0053d6"),  # very high (deep blue)
    (70.0, "#65cbf3"),  # confident (cyan)
    (50.0, "#ffdb13"),  # low (yellow)
    (-1.0, "#ff7d45"),  # very low (orange)
)


def discrete_palette(
    palette: str | Sequence[str] | None,
    n: int,
    *,
    pad: float = 0.08,
) -> list[str]:
    """Resolve *n* discrete hex colours from a palette name, colour, or list.

    - ``None`` or ``"default"``: cycles :data:`CATEGORICAL_PALETTE`.
    - Name in :data:`PALETTES`: samples *n* evenly-spaced points with endpoint
      padding *pad* so continuous colormaps work cleanly as discrete colours.
    - Single colour string (hex or CSS4 name): repeats that colour *n* times.
    - Sequence of colour strings: resolves and cycles them.
    """
    if n <= 0:
        return []
    if palette is None or (isinstance(palette, str) and palette.strip().lower() in ("", "default", "xyzrender")):
        return [CATEGORICAL_PALETTE[i % len(CATEGORICAL_PALETTE)] for i in range(n)]
    if isinstance(palette, str):
        key = palette.strip()
        if key in PALETTES:
            return sample_palette(key, n, pad=pad)
        resolved = resolve_color(key)
        return [resolved] * n
    resolved_list = [resolve_color(c) for c in palette]
    if not resolved_list:
        return [CATEGORICAL_PALETTE[i % len(CATEGORICAL_PALETTE)] for i in range(n)]
    return [resolved_list[i % len(resolved_list)] for i in range(n)]


def surface_shading_ramp(
    base_color: str,
    n_bands: int,
    cfg: RenderConfig | None = None,
    *,
    strength: float | None = None,
    shadow_sat_floor: float = 0.45,
) -> list[str]:
    """Generate *n_bands* shadow→base→highlight matte-satin hex shades.

    Uses ``xyzrender``'s warm-to-cool colour-theory shifts (``Color.lighten``
    warm-yellow highlight → base → ``Color.darken`` cool-blue shadow) scaled by
    *cfg*'s shift factors and *strength* (defaults to
    ``cfg.surface_gradient_strength`` or ``1.25``; ``0.0`` disables contrast),
    with a saturation floor on chromatic shadows so blue and red surfaces stay
    crisp and rich rather than turning muddy grey.
    """
    n = max(1, n_bands)
    base = Color.from_str(base_color)
    h_fac = cfg.hue_shift_factor if cfg is not None else 0.2
    l_fac = cfg.light_shift_factor if cfg is not None else 0.2
    s_fac = cfg.saturation_shift_factor if cfg is not None else 0.2
    s = (cfg.surface_gradient_strength if cfg is not None else 1.25) if strength is None else strength
    if n == 1 or s <= 0:
        return [base.hex] * n

    hue, lightness, saturation = base.to_hls()
    sat_weight = min(1.0, max(0.0, (saturation - 0.05) / 0.15))
    h_scale = min(1.0, max(0.0, h_fac * sat_weight * s))
    s_scale = max(0.0, s_fac * sat_weight * s)
    sat_ramp = min(1.0, s / 0.25)

    # Smooth asymptotic lightness headroom: scales cleanly with light_shift_factor * s
    # (0 -> flat lightness) without hard plateaus on pastel (lightblue) or dark (maroon)
    # bases; only true near-white (>= 0.95) / near-black (<= 0.05) clamp cleanly to base.
    l_frac = min(0.85, max(0.0, l_fac * s * 1.45))
    hi_target = max(lightness, min(0.96, max(0.88, lightness + 0.14)))
    lo_target = min(lightness, max(0.04, min(0.08, lightness - 0.14)))

    if lightness >= 0.95:
        hi = base
    else:
        d_warm = ((60.0 - hue + 180.0) % 360.0) - 180.0
        hi_h = (hue + d_warm * h_scale) % 360.0
        hi_l = max(0.0, min(1.0, lightness + (hi_target - lightness) * l_frac))
        if s_fac > 0:
            hi_s_raw = max(0.0, min(1.0, saturation * (1.0 - s_scale)))
            hi_s = max(hi_s_raw * (1.0 - 0.08 * sat_ramp), min(saturation, 0.34))
        else:
            hi_s = saturation
        hi = Color.from_hls(hi_h, hi_l, hi_s)

    if lightness <= 0.05:
        lo = base
    else:
        d_cool = ((240.0 - hue + 180.0) % 360.0) - 180.0
        lo_h = (hue + d_cool * h_scale) % 360.0
        lo_l = max(0.0, min(1.0, lightness - (lightness - lo_target) * min(0.88, l_frac * 1.15)))
        if s_fac > 0:
            lo_s_raw = max(0.0, min(1.0, saturation + (1.0 - saturation) * s_scale))
            eff_floor = saturation + (shadow_sat_floor - saturation) * sat_ramp
            lo_s = min(0.95, max(lo_s_raw, eff_floor) if saturation > 0.12 else lo_s_raw)
        else:
            lo_s = saturation
        lo = Color.from_hls(lo_h, lo_l, lo_s)

    # Sample at band centers (i + 0.5) / n so coarse 3-band surfaces avoid extreme white/black slabs
    shades: list[str] = []
    for i in range(n):
        t = (i + 0.5) / n
        c = lo.blend(base, t / 0.48) if t <= 0.48 else base.blend(hi, (t - 0.48) / 0.52)
        shades.append(c.hex)
    return shades


_BOND_DARKEN_T: float = 0.3  # blend toward black — shared by mol_color, highlight, overlay


def bond_color_from_atom(atom: Color) -> str:
    """Derive a bond colour from its atom colour: 30 % blend toward black.

    Shared by the three "set one colour, darken for bonds" paths (mol_color,
    highlight groups, overlay / ensemble per-structure).  Inline callers used
    to duplicate this with two different maths (``.darken`` vs ``.blend``);
    consolidating here keeps the three sites visually identical.
    """
    return atom.blend(Color(0, 0, 0), _BOND_DARKEN_T).hex


def _lab(color: Color) -> tuple[float, float, float]:
    r"""CIELAB (L\*, a\*, b\*) under D65."""

    def lin(v: int) -> float:
        s = v / 255.0
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    def f(t: float) -> float:
        return t ** (1 / 3) if t > 216 / 24389 else t * (841 / 108) + 4 / 29

    r, g, b = lin(color.r), lin(color.g), lin(color.b)
    fx = f((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047)
    fy = f(0.2126729 * r + 0.7151522 * g + 0.0721750 * b)
    fz = f((0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883)
    return 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)


def delta_e(c1: Color, c2: Color) -> float:
    """CIE76 perceptual colour difference. ~2.3 is just noticeable, 10 is obvious."""
    (l1, a1, b1), (l2, a2, b2) = _lab(c1), _lab(c2)
    return ((l1 - l2) ** 2 + (a1 - a2) ** 2 + (b1 - b2) ** 2) ** 0.5


@lru_cache(maxsize=1024)
def _legible_fog(base: Color, fog: Color) -> float:
    """Largest blend fraction leaving *base* ``_FOG_MIN_DELTA_E`` clear of *fog*.

    Bounding the blend fraction does not bound the result: what survives is
    ``(1 - a) * |base - fog|``, so the alpha that leaves ``#888888`` visible wipes out a
    near-white ``#d9d9d9``.  Uses full ΔE, not a lightness difference — a yellow sits
    ~3 L* from white but has chroma to spend, and would otherwise never fog at all.
    """
    if delta_e(base, fog) <= _FOG_MIN_DELTA_E:
        return 0.0  # already indistinguishable from the fog; read from the outline instead
    lo, hi = 0.0, 1.0
    for _ in range(24):  # ΔE is monotone in a for a fixed pair
        mid = (lo + hi) / 2
        if delta_e(base.blend(fog, mid), fog) >= _FOG_MIN_DELTA_E:
            lo = mid
        else:
            hi = mid
    return lo


def fog_target(background: str, fog_color: str | None = None) -> Color:
    """Colour depth fog converges on: the background, unless *fog_color* overrides it."""
    try:
        return Color.from_str(fog_color if fog_color is not None else background)
    except ValueError:
        return WHITE  # "none"/"transparent" are legal SVG fills but not colours


@overload
def fog_alpha(depth_norm: float, strength: float) -> float: ...


@overload
def fog_alpha(depth_norm: np.ndarray, strength: float) -> np.ndarray: ...


def fog_alpha(depth_norm: float | np.ndarray, strength: float) -> float | np.ndarray:
    """Fog blend fraction at a normalized depth. Shared by atoms, bonds and surfaces."""
    if isinstance(depth_norm, (int, float)):
        return min(strength * depth_norm * depth_norm, _MAX_FOG)
    return np.minimum(strength * depth_norm**2, _MAX_FOG)


def blend_fog(hex_color: str, fog: Color, alpha: float) -> str:
    """Lerp *hex_color* toward *fog* by *alpha*, floored so it stays legible."""
    base = _parse_color_str(hex_color)
    if alpha <= 0.0:
        return base.hex
    t = min(alpha, 1.0, _legible_fog(base, fog))
    if t <= 0.0:
        return base.hex
    return (
        f"#{int(base.r + (fog.r - base.r) * t):02x}"
        f"{int(base.g + (fog.g - base.g) * t):02x}"
        f"{int(base.b + (fog.b - base.b) * t):02x}"
    )
