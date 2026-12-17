# Agent notes for xyzrender

Publication-quality molecular graphics from XYZ, QM outputs, cubes, proteins (PDB/mmCIF), and related formats.

## MCP (optional)

```bash
pip install -e ".[mcp]"
# or: uv sync --extra mcp
python -m xyzrender.mcp
```

Cursor example config: [`.cursor/mcp.json`](.cursor/mcp.json).

| Tool | Use when |
|------|----------|
| `render_molecule` | Static SVG/PNG/PDF (preferred) |
| `render_gif` | Animation explicitly requested |
| `measure_geometry` | Distances / angles / dihedrals as JSON |
| `inspect_structure` | Atom count, formula, cube/cell/TS/NCI hints |
| `list_presets` | Built-in names for `config=` (JSON path also OK) |

Atom indices and bond pairs are **1-indexed**. `ts` / `nci` are graph overlays; `nci_surf` is a volumetric RDG cube. `surf` / `void` are geometry-only SES surfaces / cavities. Do not open the interactive viewer.

## Python API (0.4+)

```python
from xyzrender import load, render, render_gif, measure, compute_void

mol = load("mol.xyz")
render(mol, output="fig.png", hy=True)
render(mol, output="surf.svg", surf=True)          # SES surface
render(mol, output="esp.svg", esp="esp.cube")       # pure-SVG cube surfaces
render(mol, output="nci.svg", nci_surf="grad.cube") # not nci= for cubes
measure(mol)  # dict with distances / angles / dihedrals
```

Breaking vs 0.3.x: use `nci=` for graph NCI detection, `nci_surf=` for volumetric cubes; `cube_color=` replaces `mo_pos_color` / `dens_color`; `surface_outline_width=` replaces `mo_outline_width`.
