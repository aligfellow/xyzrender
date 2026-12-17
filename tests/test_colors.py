"""Tests for color blending logic."""

import numpy as np
import pytest

from xyzrender.colors import (
    _FOG_MIN_DELTA_E,
    _MAX_FOG,
    CATEGORICAL_PALETTE,
    Color,
    blend_fog,
    delta_e,
    discrete_palette,
    fog_alpha,
    fog_target,
    get_band_colors,
    palette_color,
    surface_shading_ramp,
)
from xyzrender.types import RenderConfig

WHITE = Color(255, 255, 255)
BLACK = Color(0, 0, 0)


def _plain_lerp(hex_c: str, fog: Color, alpha: float) -> str:
    """What blend_fog would return with no legibility floor."""
    return Color.from_str(hex_c).blend(fog, alpha).hex


@pytest.mark.parametrize("bands", [2, 3, 4, 5])
def test_band_colors_preserve_contrast_and_flat_colors(bands):
    cfg = RenderConfig(gradient_bands=bands)
    for color in (Color.from_hex("#3267ab"), WHITE):
        palette = get_band_colors(color, cfg, 1.0)
        lightness = [shade.to_hls()[1] for shade in palette]
        assert len(set(palette)) == bands
        assert lightness == sorted(lightness, reverse=True)
        if color == WHITE:
            assert all(shade.r == shade.g == shade.b < 255 for shade in palette)
        else:
            assert lightness[0] > color.to_hls()[1] > lightness[-1]
        assert get_band_colors(color, cfg, 0) == [color] * bands
    yellow = Color(255, 255, 0)
    assert get_band_colors(yellow, cfg, 0) == [yellow] * bands


def test_fog_alpha_ramp():
    a = fog_alpha(np.linspace(0.0, 1.0, 50), 1.2)
    assert a[0] == 0.0
    assert np.all(np.diff(a) >= 0)
    assert fog_alpha(0.5, 1.0) == 0.25  # quadratic ease-in keeps the front crisp
    assert fog_alpha(1.0, 100.0) == _MAX_FOG


def test_blend_fog_clamps_alpha():
    assert blend_fog("#abcdef", WHITE, 0.0) == "#abcdef"
    assert blend_fog("#abcdef", WHITE, -1.0) == "#abcdef"
    assert blend_fog("#000000", WHITE, 5.0) == blend_fog("#000000", WHITE, 1.0)


def test_light_colour_cannot_wash_into_the_page():
    """#154: pmol carbon washed to #f4f4f4, and its hydrogen would go grey if fogged."""
    carbon = blend_fog("#d9d9d9", WHITE, 1.0)
    assert carbon != "#ffffff"
    assert delta_e(Color.from_str(carbon), WHITE) >= _FOG_MIN_DELTA_E - 0.5
    # already at the floor: no contrast left to spend, so it must not move at all
    assert all(blend_fog("#fafafa", WHITE, a) == "#fafafa" for a in (0.35, _MAX_FOG, 1.0))


def test_floor_is_a_backstop_only():
    """It may bind only on colours already near the page. #ffff30 is the ΔE-vs-lightness
    case: ~3 L* from white, but with chroma to spend — judged on lightness it would freeze."""
    for hex_c in ("#000000", "#989898", "#ff0d0d", "#7f7fbf", "#ffff30"):
        assert blend_fog(hex_c, WHITE, _MAX_FOG) == _plain_lerp(hex_c, WHITE, _MAX_FOG)
    assert blend_fog("#d9d9d9", WHITE, _MAX_FOG) != _plain_lerp("#d9d9d9", WHITE, _MAX_FOG)


def test_fog_follows_the_background():
    """Fog was hardcoded white, so on a dark page atoms got *brighter* as they receded."""
    assert fog_target("black") == BLACK
    assert fog_target("#ffffff", "steelblue") == Color.from_str("steelblue")
    assert fog_target("none") == WHITE  # a legal SVG fill, but not a colour
    assert int(blend_fog("#d9d9d9", fog_target("black"), _MAX_FOG)[1:3], 16) < 0xD9


def test_white_reverse_plasma_endpoints():
    assert palette_color("white_reverse_plasma", 0.0).hex == "#ffffff"
    assert palette_color("white_reverse_plasma", 1.0).hex == "#0d0887"


def test_colorbar_unit_is_xml_text():
    from xml.etree import ElementTree as ET

    from xyzrender.cmap import colorbar_svg

    elements = colorbar_svg(0, 1, "coolwarm", 800, 800, 20, "black", unit="E & F < G")
    root = ET.fromstring("<svg>" + "".join(elements) + "</svg>")
    assert any(element.text == "E & F < G" for element in root.iter("text"))


def test_discrete_palette():
    """discrete_palette handles default, named colormaps, single colours, and lists."""
    assert discrete_palette(None, 3) == list(CATEGORICAL_PALETTE[:3])
    vir = discrete_palette("viridis", 5)
    assert len(vir) == 5
    assert all(c.startswith("#") and len(c) == 7 for c in vir)
    assert discrete_palette("steelblue", 2) == ["#4682b4", "#4682b4"]


def test_surface_shading_ramp_invariants():
    """surface_shading_ramp scales with strength, stays monotonic, and honours shift factors."""
    ramp = surface_shading_ramp("#3b6ea5", 9)
    assert len(ramp) == 9
    assert ramp[0] != ramp[-1]
    for hex_base in ("#4682b4", "#d97742"):
        assert Color.from_hex(surface_shading_ramp(hex_base, 3)[-1]).to_hls()[1] <= 0.78

    assert len(set(surface_shading_ramp("#4f8fd6", 9, RenderConfig(surface_gradient_strength=0.0)))) == 1
    assert (
        len(
            set(
                surface_shading_ramp(
                    "#4f8fd6", 9, RenderConfig(atom_gradient_strength=0.0, surface_gradient_strength=1.5)
                )
            )
        )
        > 1
    )

    def _l_span(colors: list[str]) -> float:
        return Color.from_hex(colors[-1]).to_hls()[1] - Color.from_hex(colors[0]).to_hls()[1]

    spans = [
        _l_span(surface_shading_ramp("#4f8fd6", 9, RenderConfig(surface_gradient_strength=s))) for s in (0.4, 1.25, 2.2)
    ]
    assert spans[0] < spans[1] < spans[2]

    for col in ("ivory", "aliceblue", "#f5f5f5", "#1a1a2e", "#000000"):
        for s in (1.25, 2.0):
            ls = [Color.from_hex(h).to_hls()[1] for h in surface_shading_ramp(col, 9, strength=s)]
            assert all(ls[i] <= ls[i + 1] + 1e-6 for i in range(len(ls) - 1))
    assert 180.0 <= Color.from_hex(surface_shading_ramp("#4f8fd6", 9, strength=2.2)[0]).to_hls()[0] <= 265.0

    for col in ("lightblue", "lightsteelblue", "maroon", "darkgreen", "#222222"):
        assert len(set(surface_shading_ramp(col, 6))) == 6

    ls_flat = [
        Color.from_hex(h).to_hls()[1]
        for h in surface_shading_ramp("steelblue", 5, RenderConfig(light_shift_factor=0.0))
    ]
    assert max(ls_flat) - min(ls_flat) < 0.03

    base_s = Color.from_str("steelblue").to_hls()[2]
    r0 = surface_shading_ramp("steelblue", 6, RenderConfig(saturation_shift_factor=0.0, hue_shift_factor=0.0))
    assert all(abs(Color.from_hex(h).to_hls()[2] - base_s) < 0.03 for h in r0)
