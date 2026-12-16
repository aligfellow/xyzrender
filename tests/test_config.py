"""Tests for config loading and merging via the public build_config() API."""

import json
from dataclasses import replace

import pytest

from xyzrender import build_config
from xyzrender.config import build_render_config, load_config
from xyzrender.types import OverlayConfig, RenderConfig


def test_default_preset_has_gradient_and_fog():
    cfg = build_config("default")
    assert cfg.gradient is True
    assert cfg.gradient_bands == 3
    assert cfg.fog is True
    banded = build_config("cartoon")
    assert banded.gradient == "bands"
    assert banded.gradient_bands == 3
    assert banded.atom_interlocking is True
    assert banded.hide_h is False
    assert build_config("cartoon", no_hy=True).hide_h is True
    assert build_config("cartoon", gradient=True).gradient is True


def test_flat_preset_has_no_gradient():
    cfg = build_config("flat")
    assert cfg.gradient is False


def test_mtube_preset_is_flat_with_stroke():
    cfg = build_config("mtube")
    assert cfg.atom_scale == 0.0
    assert cfg.bond_color_by_element is True
    assert cfg.bond_gradient is False
    assert cfg.gradient is False
    assert cfg.bond_outline_color == "#000000"
    assert cfg.bond_outline_width > 0
    assert cfg.region_specs is not None
    assert "M" in cfg.region_specs


def test_paton_preset_has_no_bond_orders():
    cfg = build_config("paton")
    assert cfg.bond_orders is False


def test_pmol_preset_enables_element_colored_bonds():
    cfg = build_config("pmol")
    assert cfg.bond_color_by_element is True
    assert cfg.bond_gradient is True
    assert cfg.bond_orders is False
    assert cfg.bond_outline_color == "#000000"
    assert cfg.bond_outline_width > 0


def test_graph_preset_config():
    cfg = build_config("graph")
    assert cfg.atom_stroke_color == "atom"
    assert cfg.atom_wash == 0.78
    assert cfg.atoms_above_bonds is True
    assert cfg.bond_color == "#27a8ad"


def test_graph_preset_does_not_mutate_default_colors():
    baseline = build_config("default")
    graph_cfg = build_config("graph")
    after = build_config("default")
    tube_cfg = build_config("tube")

    assert graph_cfg.color_overrides is not None
    assert "O" in graph_cfg.color_overrides
    assert baseline.color_overrides == {"C": "#aaaaaa"}
    assert after.color_overrides == {"C": "#aaaaaa"}
    assert tube_cfg.color_overrides is not None
    assert "O" not in tube_cfg.color_overrides


def test_nonexistent_preset_raises():
    with pytest.raises(FileNotFoundError):
        build_config("nonexistent_preset_xyz")


def test_custom_json_file(tmp_path):
    path = tmp_path / "custom.json"
    path.write_text(json.dumps({"canvas_size": 500, "gradient": False, "gradient_bands": 4}))
    cfg = build_config(str(path))
    assert cfg.canvas_size == 500
    assert cfg.gradient is False
    smooth = build_config(str(path), gradient="smooth", gradient_bands=None)
    assert smooth.gradient == "smooth"
    assert smooth.gradient_bands == 4


@pytest.mark.parametrize("base_kind", ["name", "mapping", "typed"])
def test_kwarg_overrides_preset(base_kind):
    """Explicit kwargs win over preset values."""
    base = "default" if base_kind == "name" else load_config("default")
    if base_kind == "typed":
        base = build_config(base)
    cfg = build_config(
        base,
        gradient=False,
        gradient_bands=2,
        canvas_size=400,
        bond_color="teal",
        nci_color="magenta",
        ts_color="cyan",
        ts_dash="2,3",
    )
    assert cfg.gradient is False
    assert cfg.gradient_bands == 2
    assert cfg.canvas_size == 400
    assert cfg.fog is True  # not overridden
    assert cfg.bond_color == "#008080"
    assert cfg.nci_color == "#ff00ff"
    assert cfg.ts_color == "#00ffff"
    assert cfg.ts_dash == (2.0, 3.0)
    assert cfg.bond_color_by_element is False


@pytest.mark.parametrize("typed", [False, True])
def test_omission_preserves_base_and_false_disables(typed):
    flags = dict.fromkeys(("transparent", "hide_bonds", "haptic", "show_indices", "cbar", "cmap_symm", "dof"), True)
    definition = {**flags, "auto_orient": False, "hide_h": False}
    base = build_config(definition) if typed else definition
    inherited = build_config(base)
    disabled = build_config(
        base,
        transparent=False,
        hide_bonds=False,
        haptic=False,
        show_indices=False,
        cbar=False,
        cmap_symm=False,
        dof=False,
    )
    assert all(getattr(inherited, name) is True for name in flags)
    assert all(getattr(disabled, name) is False for name in flags)
    assert inherited.auto_orient is False
    assert inherited.hide_h is False
    assert all((getattr(base, name) if isinstance(base, RenderConfig) else base[name]) is True for name in flags)


def test_factory_normalizes_only_incoming_overrides_and_owns_working_state():
    # A raw alias must not outrank an explicitly supplied canonical field.
    assert build_render_config({"mo_iso": 0.05}, {"mo_isovalue": 0.02}).mo_isovalue == 0.02
    assert build_config({"mo_isovalue": 0.02}).mo_isovalue == 0.02
    assert build_config({"overlay": None}).overlay == OverlayConfig()
    base = build_config("default")
    overlay = OverlayConfig(color="teal")
    result = build_render_config(base, {"overlay": overlay, "background": "ivory"})
    assert result.background == "#fffff0"
    assert result.overlay.color == "teal"  # typed values are already admitted
    assert result.overlay is not overlay
    assert result.vectors is not base.vectors
    assert result.annotations is not base.annotations
    assert result.style_regions is not base.style_regions
    assert base.background == "#ffffff"


@pytest.mark.parametrize("kind", ["mapping", "name", "file", "typed"])
def test_overlay_style_uses_public_config_defaults(kind, tmp_path):
    definition = {"bond_gap": 0.3}
    if kind == "name":
        definition = "tube"
    elif kind == "file":
        path = tmp_path / "overlay.json"
        path.write_text(json.dumps(definition))
        definition = str(path)
    elif kind == "typed":
        definition = RenderConfig(bond_gap=0.3)
    cfg = build_config({"overlay": {"atom_scale": 4, "config": definition}})
    assert cfg.overlay.config == build_config(definition)
    assert cfg.overlay.atom_scale == 4  # Scalar overrides remain separate.


def test_named_colors_resolved_to_hex():
    cfg = build_config("default", background="ivory")
    assert cfg.background == "#fffff0"


def test_paton_colors_resolved():
    """Paton preset uses named colors — verify they are resolved to hex."""
    cfg = build_config("paton")
    if cfg.color_overrides:
        for v in cfg.color_overrides.values():
            assert v.startswith("#"), f"Color not resolved to hex: {v}"


def test_build_config_returns_render_config():
    cfg = build_config("default")
    assert isinstance(cfg, RenderConfig)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gradient", "band"),
        ("gradient_bands", 0),
        ("gradient_bands", 1),
        ("gradient_bands", True),
        ("gradient_bands", 2.5),
        ("gradient_bands", "3"),
    ],
)
def test_invalid_gradient_settings_rejected_at_config_edge(field, value):
    with pytest.raises(ValueError, match="gradient"):
        build_config("default", **{field: value})


def test_build_config_orient_param():
    cfg_off = build_config("default", orient=False)
    assert cfg_off.auto_orient is False
    cfg_on = build_config("default", orient=True)
    assert cfg_on.auto_orient is True


def test_build_config_ts_and_nci_bonds():
    """build_config expects 0-indexed pairs (internal convention)."""
    pairs = [(0, 4)]
    cfg = build_config("default", ts_bonds=pairs, nci_bonds=[(1, 6)])
    pairs.clear()
    assert cfg.ts_bonds == [(0, 4)]
    assert cfg.nci_bonds == [(1, 6)]


def test_build_config_vdw_indices():
    cfg_all = build_config("default", show_vdw=True)
    assert cfg_all.show_vdw is True
    assert cfg_all.vdw_indices is None
    cfg_sel = build_config("default", vdw_indices=[0, 2])
    assert cfg_sel.show_vdw is True
    assert cfg_sel.vdw_indices == [0, 2]
    cfg_empty = build_config("default", show_vdw=True, vdw_indices=[])
    assert cfg_empty.show_vdw is True
    assert cfg_empty.vdw_indices == []
    cfg_off = build_config("default")
    assert cfg_off.show_vdw is False
    assert cfg_off.vdw_indices is None
    cfg_explicit_off = build_config("default", show_vdw=False, vdw_indices=[0, 2])
    assert cfg_explicit_off.show_vdw is False
    assert cfg_explicit_off.vdw_indices == [0, 2]


def test_render_config_vdw_indices_direct():
    assert RenderConfig().show_vdw is False
    cfg_sel = RenderConfig(vdw_indices=[0, 2])
    assert cfg_sel.show_vdw is True
    assert cfg_sel.vdw_indices == [0, 2]
    assert RenderConfig(vdw_indices=[]).show_vdw is False
    assert RenderConfig(show_vdw=False, vdw_indices=[0, 2]).show_vdw is False
    assert replace(cfg_sel, show_vdw=False).show_vdw is False
    assert build_render_config(cfg_sel, {}).show_vdw is True
    assert build_render_config(cfg_sel, {"show_vdw": False}).show_vdw is False


def test_build_config_show_indices():
    cfg = build_config("default", show_indices=True, idx_format="s")
    assert cfg.show_indices is True
    assert cfg.idx_format == "s"


def test_build_config_cmap_range():
    cfg = build_config("default", cmap_range=(-1.0, 1.0))
    assert cfg.cmap_range == (-1.0, 1.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"surface_style": "solid"}, "Invalid surface_style: 'solid'"),
        ({"surface_gradient_strength": -0.1}, "surface_gradient_strength"),
        ({"surface_gradient_strength": float("inf")}, "surface_gradient_strength"),
        ({"surf_layer": "middle"}, "surf_layer"),
        ({"surf_layer": "interleaved"}, "surf_layer"),
        ({"surf_probe": -0.5}, "surf_probe"),
        ({"surf_probe": float("nan")}, "surf_probe"),
        ({"void_probe": 0.0}, "void_probe"),
        ({"surface_outline_width": -1.0}, "surface_outline_width"),
        ({"surface_bands": 2.5}, "surface_bands"),
    ],
)
def test_invalid_surface_config_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        build_config("default", **kwargs)


def test_invalid_surface_dict_and_direct_render_config_rejected():
    with pytest.raises(ValueError, match=r"Unrecognized config key\(s\): mo_blur, mo_upsample"):
        build_config({"mo_blur": 0.8, "mo_upsample": 3})
    with pytest.raises(ValueError, match="Unknown nci_mode: 'pixel'"):
        build_config({"nci_mode": "pixel"})
    with pytest.raises(ValueError, match="Invalid surface_style"):
        build_render_config(RenderConfig(surface_style="bogus"), {})
    with pytest.raises(ValueError, match="surface_bands"):
        build_render_config(RenderConfig(surface_bands=1), {})
