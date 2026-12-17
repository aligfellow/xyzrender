"""Tests for export.py — SVG → PNG/PDF/TIFF conversion."""

from io import BytesIO

import pytest
from PIL import Image

from xyzrender.export import svg_raster_dimensions, svg_to_pdf, svg_to_png, svg_to_png_bytes, svg_to_tiff

SIMPLE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"><circle cx="50" cy="50" r="40" fill="red"/></svg>'
)
WIDE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 800" width="1000" height="800">'
    '<rect x="950" y="10" width="40" height="40" fill="blue"/></svg>'
)


@pytest.fixture
def cairosvg():
    return pytest.importorskip("cairosvg", reason="cairosvg required")


def test_svg_raster_dimensions_wide_viewbox():
    w, h = svg_raster_dimensions(WIDE_SVG, size=800)
    assert (w, h) == (800, 640)


@pytest.mark.parametrize(("fit_viewbox", "expected_size"), [(False, (800, 800)), (True, (800, 640))])
def test_svg_to_png_bytes_square_and_fit_viewbox(cairosvg, monkeypatch, fit_viewbox, expected_size):
    monkeypatch.setattr("xyzrender.export._has_resvg", lambda: False)
    png = svg_to_png_bytes(WIDE_SVG, size=800, fit_viewbox=fit_viewbox)
    assert Image.open(BytesIO(png)).size == expected_size


@pytest.mark.parametrize(("fn", "ext", "magic"), [(svg_to_png, "png", b"\x89PNG"), (svg_to_pdf, "pdf", b"%PDF")])
def test_svg_to_png_and_pdf_write_file(cairosvg, tmp_path, fn, ext, magic):
    out = tmp_path / f"out.{ext}"
    fn(SIMPLE_SVG, str(out))
    assert out.exists()
    assert out.stat().st_size > 0
    assert out.read_bytes()[:4] == magic


def test_svg_to_png_cairosvg_fallback_preserves_aspect_ratio(cairosvg, monkeypatch, tmp_path):
    monkeypatch.setattr("xyzrender.export._has_resvg", lambda: False)
    wide = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100" width="200" height="100"></svg>'
    out = tmp_path / "wide.png"
    svg_to_png(wide, str(out), dpi=96)
    img = Image.open(out)
    assert img.width == 2 * img.height


def test_svg_to_tiff_writes_deflate_tiff(cairosvg, tmp_path):
    out = tmp_path / "out.tiff"
    svg_to_tiff(SIMPLE_SVG, str(out), size=120, dpi=150)
    assert out.exists()
    img = Image.open(out)
    assert img.format == "TIFF"
    assert img.width > 0
    assert img.height > 0
    assert img.info.get("compression") == "tiff_adobe_deflate"


def test_svg_to_png_exact_dpi_dimensions(cairosvg, tmp_path):
    """ViewBox SVGs rasterize to exact dpi/96 pixel sizes (no integer zoom quantization)."""
    svg_800 = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 800" width="800" height="800">'
        '<circle cx="400" cy="400" r="100" fill="red"/></svg>'
    )
    for dpi, expected in ((72, 600), (150, 1250), (300, 2500)):
        out = tmp_path / f"dpi_{dpi}.png"
        svg_to_png(svg_800, str(out), dpi=dpi)
        assert Image.open(out).size == (expected, expected)
