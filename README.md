<p align="center">
  <img src="docs/source/_static/branding/logo_big.svg" alt="xyzrender" width="720" />
</p>

# xyzrender: Publication-quality molecular graphics.

Render molecular structures as publication-quality SVG, PNG, PDF, TIFF, and animated GIF from XYZ, mol/SDF, MOL2, PDB/mmCIF, CJSON, SMILES, CIF, SHELXL, cube files, quantum chemistry input or output — from the command line or from Python/Jupyter.

[![PyPI Downloads](https://static.pepy.tech/badge/xyzrender)](https://pepy.tech/projects/xyzrender)
[![License](https://img.shields.io/github/license/aligfellow/xyzrender)](https://github.com/aligfellow/xyzrender/blob/main/LICENSE)
[![Powered by: uv](https://img.shields.io/badge/-uv-purple)](https://docs.astral.sh/uv)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Typing: ty](https://img.shields.io/badge/typing-ty-EFC621.svg)](https://github.com/astral-sh/ty)
[![GitHub Workflow Status](https://img.shields.io/github/actions/workflow/status/aligfellow/xyzrender/ci.yml?branch=main&logo=github-actions)](https://github.com/aligfellow/xyzrender/actions)
[![Codecov](https://img.shields.io/codecov/c/github/aligfellow/xyzrender)](https://codecov.io/gh/aligfellow/xyzrender)
[![Documentation](https://readthedocs.org/projects/xyzrender/badge/?version=latest)](https://xyzrender.readthedocs.io/en/latest/)
[![Docs](https://img.shields.io/badge/docs-readthedocs-blue?logo=readthedocs)](https://xyzrender.readthedocs.io)

xyzrender turns molecular structures into clean vector SVG graphics — plus PNG, PDF, TIFF, and animated GIF — ready for papers, presentations, and supporting information. It reads XYZ, mol/SDF, MOL2, PDB/mmCIF, CJSON, SMILES, CIF, SHELXL, cube files, and QM input/output files from Gaussian, ORCA, NWChem, Q-Chem, Psi4, MOPAC, GAMESS, Turbomole, and periodic codes (VASP, Quantum ESPRESSO, SIESTA, ABINIT, CP2K). The SVG rendering approach is built on and inspired by [**xyz2svg**](https://github.com/briling/xyz2svg) by [Ksenia Briling **@briling**](https://github.com/briling).

Most molecular visualisation tools require manual setup: loading files into a GUI, tweaking camera angles, exporting at the right resolution and adding specific TS or NCI bonds. `xyzrender` skips this. One command gives you a (mostly) oriented, depth-cued structure with correct bond orders, aromatic ring rendering, automatic bond connectivity, with automatic TS / NCI bond detection. Orientation control is available through an interface to [**v**](https://github.com/briling/v) by [Ksenia Briling **@briling**](https://github.com/briling).

![TS bimp full nci](examples/images/bimp_nci_ts.gif)

**What it handles out of the box:**

- **Bond orders and aromaticity** — double bonds, triple bonds, and aromatic ring notation detected automatically from geometry via [`xyzgraph`](https://github.com/aligfellow/xyzgraph)
- **Transition state bonds** — forming/breaking bonds rendered as dashed lines, detected automatically from imaginary frequency vibrations via [`graphRC`](https://github.com/aligfellow/graphRC)
- **Stereochemistry labels** — R/S, E/Z, axial, planar (metallocene and CIP), and helical chirality labels detected and annotated automatically via [`xyzgraph`](https://github.com/aligfellow/xyzgraph)
- **Non-covalent interactions** — hydrogen bonds and other weak interactions shown as dotted lines, detected automatically via [`xyzgraph`](https://github.com/aligfellow/xyzgraph)
- **Bond display rules** — selectively hide or add bonds using element categories (`M`, `sbm`, `L`, `het`), element pairs (`M-L`, `Fe-het`), pi-coordination (`M-pi`), or atom indices; haptic mode replaces pi-coordination fans with single centroid bonds
- **Surfaces** — pure-vector molecular orbitals, electron density, ESP colormapping, generic `--cube` / `--cube-map`, NCI surfaces, molecular envelopes (`--surf`), internal cavities (`--void`), and interlocked vdW spheres ([CineMol](https://github.com/moltools/CineMol)-style); `banded` (default), `smooth`, `flat`, `creased`, `schematic`, `mesh`, `contour`, and `dot` styles with opt-in outlines and `--rot` camera rotation
- **Proteins (PDB & mmCIF)** — zero-BioPython pure-SVG ribbons (`cartoon`, `cylinders`, `tube`), active-site `--focus` / `--pocket` / `--sidechains` with NCIs and labels, `plddt`/`bfactor` colouring, residue `--hl`, `--surf-color hydrophobicity|chain`, and protein or docked-ligand overlays
- **Styling** — highlight & molecule color, radius scaling (by element, category, or index), per-atom fill opacity (bond-agnostic), style regions, atom property colormaps with colorbar, and depth-of-field / depth-fog effects
- **Annotations** — distances, angles, dihedrals, custom labels, atom indices, and 3D vector arrows (dipoles, forces, fields)
- **Structural overlay** — overlay two structures in contrasting colours; auto-aligned by best-fit (centres on the metals when present, falls back to fuzzy substructure matching that tolerates atom substitutions, then geometric best-fit). Override with `--align-atoms`. Per-overlay style knobs; `--no-align` keeps raw coords
- **Conformer ensemble** — overlay all frames from a multi-frame XYZ trajectory, with palette colouring and opacity control
- **Convex hull, metal polyhedra, hull faces & pores** — semi-transparent facets over selected atoms, rings, or metal coordination shells; exposed faces of molecular cages; and pore rendering
- **GIF animations** — rotation, TS vibration, vibrational transitions, trajectories, diffuse/assembly and depth-of-field animations
- **Input formats** — XYZ, mol/SDF, MOL2, PDB, mmCIF, CJSON, SMILES, CIF, SHELXL, cube files, and QM input/output from Gaussian, ORCA, NWChem, Q-Chem, Psi4, MOPAC, GAMESS, Turbomole, CP2K, VASP, Quantum ESPRESSO, SIESTA, and ABINIT
- **Crystal / periodic structures** — unit cell box, ghost atoms, supercells, and crystallographic axis arrows; auto-detected from VASP POSCAR, QE pw.in, SIESTA FDF, ABINIT, CP2K, SHELXL `.res`/`.ins`, CIF, CJSON, PDB `CRYST1`, and extXYZ `Lattice=` headers
- **Multiple output formats** — vector SVG (default), PNG, PDF, TIFF, and GIF — all from the same command

**Preconfigured but extensible.** Built-in presets (`default`, `flat`, `paton`, `pmol`, `skeletal`, `bubble`, `cartoon`, `vdw`, `tube`, `mtube`, `btube`, `wire`, `graph`) cover common use cases. Every setting — colors, radii, bond widths, gradients, fog — can be overridden via CLI flags or a custom JSON config file.

```bash
xyzrender caffeine.xyz                          # SVG with sensible defaults
xyzrender ts.out --ts -o figure.png             # TS with dashed bonds as PNG
xyzrender caffeine.xyz --gif-rot -go movie.gif  # rotation GIF for slides
```

See web app by [@BNNLab](https://github.com/bnnlab) [**xyzrender-web.streamlit.app**](https://xyzrender-web.streamlit.app/).

## Installation

```bash
pip install xyzrender                                              # stable from PyPI
uv tool install xyzrender                                          # or via uv
uvx xyzrender mol.xyz                                              # try without installing
pip install git+https://github.com/aligfellow/xyzrender.git        # from source
```

Optional extras (`[smi]`, `[cif]`, `[shelxl]`, `[v]`, `[all]`) and full setup in the [installation docs](https://xyzrender.readthedocs.io/en/latest/installation.html).

## Quick start

```bash
xyzrender caffeine.xyz                                    # XYZ → SVG, auto-oriented
xyzrender calc.out --ts                                   # QM output with TS bonds
xyzrender caffeine.xyz --config pmol --hy                 # preset + hydrogens
xyzrender 7rpz.pdb --focus 6IC --pocket --nci --surf      # protein active site
xyzrender caffeine.xyz --gif-rot -go caffeine.gif         # rotation GIF
```

```python
from xyzrender import load, render, render_gif

mol = load("caffeine.xyz")
render(mol)                          # displays inline in Jupyter
render(mol, config="paton", hy=True) # any CLI flag works as a kwarg
render_gif(mol, gif_rot="y")
```

Full usage, the Python API guide, every flag, and runnable examples live in the [documentation](https://xyzrender.readthedocs.io) and the [`examples/examples.ipynb`](examples/examples.ipynb) notebook.

## Feature gallery

### Presets

| Default | Flat | Paton (PyMOL-like) | Pmol | 
|---------|------|--------------------|------|
| ![default](examples/images/caffeine_default.svg) | ![flat](examples/images/caffeine_flat.svg) | ![paton](examples/images/caffeine_paton.svg) | ![pmol](examples/images/caffeine_pmol.svg) | 

| Skeletal | Bubble | Tube | BTube |
|--------|------|------------|-----|
| ![skeletal](examples/images/caffeine_skeletal.svg) | ![bubble](examples/images/caffeine_bubble.svg) | ![tube](examples/images/caffeine_tube.svg) | ![btube](examples/images/caffeine_btube.svg) |

| Wire | Graph | MTube | vdW |
|--|--|--|--|
| ![wire](examples/images/caffeine_wire.svg) | ![graph](examples/images/caffeine_graph.svg) | ![mtube](examples/images/caffeine_mtube.svg) | ![vdw](examples/images/caffeine_vdw.svg) |

| Cartoon | vdW + `gradient="bands"` |
|---------|----------------------------|
| ![Cartoon caffeine](examples/images/caffeine_cartoon.svg) | ![Banded VdW caffeine](examples/images/caffeine_vdw_bands.svg) |

| MTube + `unbond pi` | `haptic` |
|--|--|
| ![mtube](examples/images/mnh_mtube.svg) | ![haptic](examples/images/mnh_haptic.svg) |


### Style regions

| Tube + ball-stick region | Tube + ball-stick, NCI, vdW | MTube cage + Paton guest |
|--------------------------|-----------------------------|--------------------------|
| ![region](examples/images/caffeine_region.svg) | ![bimp regions](examples/images/bimp_regions.svg) | ![pd cage](examples/images/pd_cage_mtube.svg) |

### Display options

| All H | Some H | No H | Aromatic | Kekule |
|-------|--------|------|----------|--------|
| ![all H](examples/images/ethanol_all_h.svg) | ![some H](examples/images/ethanol_some_h.svg) | ![no H](examples/images/ethanol_no_h.svg) | ![benzene](examples/images/benzene.svg) | ![kekule](examples/images/caffeine_kekule.svg) |

### vdW spheres

| All atoms | Partial | Paton-style |
|-----------|---------|-------------|
| ![vdw](examples/images/asparagine_vdw.svg) | ![vdw partial](examples/images/asparagine_vdw_partial.svg) | ![vdw paton](examples/images/asparagine_vdw_paton.svg) |

### Convex hull

| Benzene ring | Anthracene rings | Auto rings | Rotation |
|--------------|------------------|------------|----------|
| ![benzene hull](examples/images/benzene_ring_hull.svg) | ![anthracene hull](examples/images/anthracene_hull.svg) | ![mnh hull](examples/images/mnh_hull_rings.svg) | ![anthracene rot](examples/images/anthracene_hull.gif) |

### Metal coordination polyhedra

| MOF-5 (ZnO₄) | Zr oxocluster (ZrO₈) |
|--------------|----------------------|
| ![MOF-5 metals](examples/images/mof5_metals_hull.gif) | ![Zr oxocluster metals](examples/images/zr_oxocluster_metals_hull.gif) |

### Hull faces & pore detection

| Buckyball faces | Buckyball pore | MOF-5 faces | MOF-5 pore | MOF-5 combo | Rotation |
|-----------------|----------------|-------------|------------|-------------|----------|
| ![buckyball faces](examples/images/buckyball_faces.svg) | ![buckyball pore](examples/images/buckyball_pore.svg) | ![mof5 faces](examples/images/mof5_faces.svg) | ![mof5 pore](examples/images/mof5_pore.svg) | ![mof5 combo](examples/images/mof5_faces_pore.svg) | ![mof5 rot](examples/images/mof5_faces_pore.gif) |

### Highlight & molecule color

| Default (orchid) | Custom colour | Multi-group | Mol color + highlight |
|------------------|---------------|-------------|-----------------------|
| ![hl](examples/images/caffeine_hl.svg) | ![hl custom](examples/images/caffeine_hl_custom.svg) | ![multi hl](examples/images/caffeine_multi_hl.svg) | ![mol color hl](examples/images/caffeine_mol_color_hl_idx.svg) |

| Single atom scaled (Co ×2) | Multi-group (N,O ×1.4 + H ×0.8) | Per-atom opacity + radius scale |
|------------------------------|----------------------------------|---------------------------------|
| ![Co scaled](examples/images/CoCl6_scaled_Co2.svg) | ![multi scale](examples/images/caffeine_scaled_multigroup.svg) | ![atom opacity](examples/images/caffeine_atom_opacity.svg) |

### Depth of field / Glow

| DoF | Rotation | Glow (N,O atoms) |
|-----|----------|------------------|
| ![dof](examples/images/caffeine_dof.svg) | ![dof](examples/images/caffeine_dof.gif) | ![glow](examples/images/caffeine_glow.svg) |

### Structural overlay & ensemble

| Overlay | Custom colour | Cross-molecule | Per-overlay style |
|---------|---------------|----------------|-----------------------|
| ![overlay](examples/images/isothio_overlay.svg) | ![overlay custom](examples/images/isothio_overlay_custom.svg) | ![cross-molecule overlay](examples/images/isothio_overlay_cross.svg) | ![overlay styled](examples/images/isothio_overlay_styled.svg) |

| Ensemble (spectral) | Ensemble (CPK) | Ensemble (viridis) |
|---------------------|----------------|--------------------|
| ![ensemble](examples/images/triphenylbenzol_ensemble.svg) | ![ensemble cpk](examples/images/triphenylbenzol_ensemble_cpk.svg) | ![ensemble custom](examples/images/triphenylbenzol_ensemble_custom.svg) |

### Transition states

| Auto TS | Manual TS | QM output |
|---------|-----------|-----------|
| ![ts](examples/images/sn2_ts.svg) | ![ts man](examples/images/sn2_ts_man.svg) | ![bimp](examples/images/bimp_qm.svg) |

### NCIs

| Auto NCI | Selected NCI (`--nci hb`) | TS + NCI custom colours |
|----------|---------------------------|-------------------------|
| ![nci](examples/images/nci.svg) | ![hydrogen-bond NCIs](examples/images/bimp_nci_hb.svg) | ![ts nci custom](examples/images/bimp_ts_nci_custom.svg) |

### Annotations & labels

| Distances + angles + dihedrals | Custom labels | TS with labels |
|--------------------|--------|----------------|
| ![dihedral](examples/images/caffeine_dihedral.svg) | ![labels](examples/images/caffeine_labels.svg) | ![sn2 labels](examples/images/sn2_ts_label.svg) |

### Stereochemistry labels

| Isothiourea (R/S, E/Z, planar)                      | TS with stereo (Mn-H₂, `--ts --stereo`)                    |
| ------------------------------------------------------- | ----------------------------------------------------------- |
| ![isothio stereo](examples/images/isothio_stereo.svg)   | ![mn-h2 ts stereo](examples/images/mn-h2_ts_stereo.svg)    |

### Atom property colormap

| Mulliken charges (rotation) | Symmetric range | With colorbar |
|----------------------------|----------------|---------------|
| ![cmap gif](examples/images/caffeine_cmap.gif) | ![cmap](examples/images/caffeine_cmap.svg) | ![cbar](examples/images/caffeine_cmap_colorbar.svg) |

### Surfaces

| MO (HOMO) | MO (LUMO) | Density |
|-----------|-----------|---------|
| ![homo](examples/images/caffeine_homo.svg) | ![lumo](examples/images/caffeine_lumo.svg) | ![dens](examples/images/caffeine_dens.svg) |

| ESP | ESP + colorbar | ESP + coolwarm | ESP fixed range (`±0.03`) |
|-----|----------------|----------------|--------------------------|
| ![esp](examples/images/caffeine_esp.svg) | ![esp cbar](examples/images/caffeine_esp_cbar.svg) | ![esp coolwarm](examples/images/caffeine_esp_coolwarm.svg) | ![esp fixed range](examples/images/caffeine_esp_cmap_range.svg) |

| MO mesh | MO contour | MO dot | ESP mesh |
|---------|------------|--------|----------|
| ![mesh](examples/images/caffeine_homo_mesh.svg) | ![contour](examples/images/caffeine_homo_contour.svg) | ![dot](examples/images/caffeine_homo_dot.svg) | ![esp mesh](examples/images/caffeine_esp_mesh.svg) |

| Molecular surface (`--surf`) | Internal cavity (`--void`) | Density contour | Creased (`--surface-style creased`) |
|------------------------------|----------------------------|-----------------|-------------------------------------|
| ![caffeine surf](examples/images/caffeine_surf.svg) | ![pd cage void](examples/images/pd_cage_void.svg) | ![dens contour](examples/images/caffeine_dens_contour.svg) | ![pd cage creased](examples/images/pd_cage_surf_creased.svg) |

| NCI surface (H-bond) | NCI surface (pi-stack) | NCI mesh | Vector arrows |
|-----------------------|------------------------|----------|---------------|
| ![nci surf](examples/images/base-pair-nci_surf.svg) | ![nci pi](examples/images/phenol_di-nci_surf.svg) | ![nci mesh](examples/images/base-pair-nci_mesh.svg) | ![vectors](examples/images/ethanol_dip.svg) |

### Proteins (PDB & mmCIF)

| Cartoon | Back SES (`--surf`) | Hydrophobicity SES | Focused pocket + NCIs | Crystal + AlphaFold pLDDT |
|---------|---------------------|--------------------|-----------------------|---------------------------|
| ![7rpz cartoon](examples/images/7rpz_cartoon.svg) | ![7rpz surf](examples/images/7rpz_surf.svg) | ![7rpz hydro](examples/images/7rpz_hydro.svg) | ![7rpz pocket](examples/images/7rpz_pocket.svg) | ![7rpz overlay af](examples/images/7rpz_overlay_af.svg) |

### File formats

| PDB | SMILES |
|-----|--------|
| ![PDB](examples/images/ala_phe_ala.svg) | ![smiles](examples/images/cyclohexane_smi.svg) |

### Crystal / periodic structures

| Unit cell | Unwrapped | Rotation |
|-----------|-----------|----------|
| ![cell](examples/images/caffeine_cell.svg) | ![unwrap](examples/images/caffeine_cell_unwrap.svg) | ![cell rot](examples/images/caffeine_cell.gif) |

| VASP | Supercell 2×2×1 | Viewing direction |
|------|-----------------|-------------------|
| ![vasp](examples/images/NV63_vasp.svg) | ![supercell](examples/images/NV63_cell_supercell_221.svg) | ![111](examples/images/NV63_111.gif) |

### GIF animations

| Rotation | Bounce (50deg) | Trajectory (per-frame bonds) |
|----------|----------------|------------------------------|
| ![rotate](examples/images/caffeine.gif) | ![bounce](examples/images/caffeine_bounce_50.gif) | ![sn2 mep](examples/images/sn2_trj_bonds.gif) |

| TS + NCI + vdW + rotation | Trajectory | TS | Vibrational transition |
|---------------------------|------------|----|------------------------|
| ![ts rot](examples/images/bimp_nci_ts.gif) | ![trj](examples/images/bimp_trj.gif) | ![ts](examples/images/mn-h2.gif) | ![Methanol vibrational transition](examples/images/methanol.gif) |

| Overlay rotation | MO | Density | ESP |
|----------|---------------------------|------------|-----|
| ![overlay gif](examples/images/isothio_overlay.gif) | ![homo](examples/images/caffeine_homo.gif) | ![dens](examples/images/caffeine_dens.gif) | ![esp gif](examples/images/caffeine_esp.gif) |

| Vectors | Diffuse / assembly |
|-----|--------------------|
| ![vectors](examples/images/ethanol_forces_efield.gif) | ![diffuse](examples/images/caffeine_diffuse.gif) |

Each row in the gallery has its corresponding commands and Python snippets in the [docs examples](https://xyzrender.readthedocs.io/en/latest/examples.html); every flag is listed in the [CLI reference](https://xyzrender.readthedocs.io/en/latest/cli_reference.html).

## License

[MIT](LICENSE)

## Acknowledgements

The SVG rendering in xyzrender is built on and heavily inspired by [**xyz2svg**](https://github.com/briling/xyz2svg). The CPK colour scheme, core SVG atom/bond rendering logic, fog, and overall approach originate from that project.  
- [Ksenia Briling (@briling)](https://github.com/briling) — [**xyz2svg**](https://github.com/briling/xyz2svg) and [**v**](https://github.com/briling/v)
- [Iñigo Iribarren Aguirre (@iribirii)](https://github.com/iribirii) — radial gradient (pseudo-3D) rendering from [**xyz2svg**](https://github.com/briling/xyz2svg).

The interlocked-spheres rendering used by `--config vdw` and the `--vdw` overlay is adapted from [**CineMol**](https://github.com/moltools/CineMol) by David Meijer.
- D. Meijer, M.H. Medema and J.J.J. van der Hooft, *J. Cheminform.*, 2024, **16**, 58 ([DOI](https://doi.org/10.1186/s13321-024-00851-y)).

Key dependencies:

- [**xyzgraph**](https://github.com/aligfellow/xyzgraph) — bond connectivity, bond orders, aromaticity detection and non-covalent interactions from molecular geometry
- [**graphRC**](https://github.com/aligfellow/graphRC) — reaction coordinate analysis and TS bond detection from imaginary frequency vibrations
- [**cclib**](https://github.com/cclib/cclib) — parsing quantum chemistry output files (ORCA, Gaussian, Q-Chem, etc.)
- [**CairoSVG**](https://github.com/Kozea/CairoSVG) — SVG to PNG/PDF conversion
- [**Pillow**](https://github.com/python-pillow/Pillow) — GIF frame assembly
- [**resvg-py**](https://github.com/nicmr/resvg-py) — SVG to PNG conversion preserving SVG effects

Falls back to CairoSVG automatically (filters silently ignored). SVG output always contains the filters regardless.

Optional dependencies:

- [**rdkit**](https://www.rdkit.org/) — SMILES 3D embedding (`pip install 'xyzrender[smi]'`)
- [**ase**](https://wiki.fysik.dtu.dk/ase/) — CIF parsing, and ASE viewer integration (`pip install 'xyzrender[cif]'`)
- [**shelxfile**](https://github.com/dkratzert/ShelXFile) — SHELXL `.res`/`.ins` parsing (`pip install 'xyzrender[shelxl]'`)
- [**v**](https://github.com/briling/v) — interactive molecule orientation (`pip install 'xyzrender[v]'`, non-Windows only; included in `[all]` on Linux/macOS)

Contributors:

- [Ksenia Briling (@briling)](https://github.com/briling) — `vmol` integration and the [xyz2svg](https://github.com/briling/xyz2svg) foundation
- [Sander Cohen-Janes (@scohenjanes5)](https://github.com/scohenjanes5) — crystal/periodic structure support (VASP, Quantum ESPRESSO, ghost atoms, crystallographic axes), vector annotations, GIF parallelisation, Gaussian input parsing, cube/PBC performance
- [Rubén Laplaza (@rlaplaza)](https://github.com/rlaplaza) — convex hull facets, code cleanup
- [Iñigo Iribarren Aguirre (@iribirii)](https://github.com/iribirii) — logo design, radial gradients (pseudo-3D), skeletal rendering, ensemble display, supercell projection, metal tube preset, bounce rotation, glow effect, per-bond colormaps, metal coordination polyhedra
- [James O'Brien (@JamesOBrien2)](https://github.com/JamesOBrien2) — stereochemistry detection, initial protein rendering design, NCI/TS colour control and filtering, atom filtering (`--only`/`--exclude`), graph and `pmol` styling, colour palettes, ASE viewer integration, IGMH cubes, variable-atom trajectories
- [Vinicius Port (@caprilesport)](https://github.com/caprilesport) — `v` binary path discovery
- [Lucas Attia (@lucasattia)](https://github.com/lucasattia) — transparent background
- [Jonathan Di Pietro (@jonathandip)](https://github.com/jonathandip) — CVD colour palettes, bug fixes
- [Henry Teahan (@HenryTeahan)](https://github.com/HenryTeahan) — direct RDKit mol rendering, chiral hydrogen defaults, vibrational transition animations
- [Pedro Juan Royo (@Parzival1918)](https://github.com/Parzival1918) — unwrap for molecular crystals, SHELXL support
- [Geoff Hutchison (@ghutchis)](https://github.com/ghutchis) — CJSON Avogadro support (and plugin)
- [@KASSARhahaha](https://github.com/KASSARhahaha) — ESP/density projection blur fix
- [Chen-Yang Su (@chenyangsu)](https://github.com/chenyangsu) — V2000 MOL/SDF 100+ atom bond parsing fix

## Citation

xyzrender uses [xyzgraph](https://github.com/aligfellow/xyzgraph) and [graphRC](https://github.com/aligfellow/graphRC) for all molecular graph construction — bond orders, aromaticity detection, NCI interactions, and TS bond detection. If you use xyzrender in published work, please cite:

> A.S. Goodfellow* and B.N. Nguyen, *J. Chem. Theory Comput.*, 2026, DOI: [10.1021/acs.jctc.5c02073](https://doi.org/10.1021/acs.jctc.5c02073). Preprint [here](https://doi.org/10.26434/chemrxiv-2025-k69gt).

### BibTeX

```bibtex
@article{goodfellow2026xyzgraph,
  author  = {Goodfellow, A.S. and Nguyen, B.N.},
  title   = {Graph-Based Internal Coordinate Analysis for Transition State Characterization},
  journal = {J. Chem. Theory Comput.},
  year    = {2026},
  doi     = {10.1021/acs.jctc.5c02073},
}
```

## Development

### Dev setup and justfile

Requires [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just).


```bash
git clone https://github.com/aligfellow/xyzrender.git
cd xyzrender
just setup   # install dev dependencies
just check   # lint + type-check + tests
```

| Command | Description |
|---|---|
| `just check` | Run lint + type-check + tests |
| `just lint` | Format and lint with ruff |
| `just type` | Type-check with ty |
| `just test` | Run pytest with coverage |
| `just fix` | Auto-fix lint issues |
| `just build` | Build distribution |
| `just setup` | Install all dev dependencies |

### CI

GitHub Actions runs lint, type-check, and tests on every push to `main` and every PR targeting `main`. Coverage is uploaded to [Codecov](https://codecov.io).

## Template
Generated from [aligfellow/python-template](https://github.com/aligfellow/python-template).

<details>
<summary>Updating from the template</summary>

If this project was created with [copier](https://copier.readthedocs.io/), you can pull in upstream template improvements:

```bash
# Run from the project root
copier update --trust
```

This will:

1. Fetch the latest version of the template
2. Re-ask any questions whose defaults have changed
3. Re-render the templated files with your existing answers
4. Apply the changes as a diff — your project-specific edits are preserved via a three-way merge

If there are conflicts (e.g. you modified the `justfile` and so did the template), copier will leave standard merge conflict markers (`<<<<<<<` / `>>>>>>>`) for you to resolve manually.

The `--trust` flag is required because the template defines tasks (used for `git init` on first copy). The tasks don't run during update, but copier requires trust for any template that declares them.

Requires that the project was originally created with `copier copy`, not the plain GitHub "Use this template" button.

</details>
