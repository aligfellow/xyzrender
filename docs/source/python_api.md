# Python API Guide

Use **`load()`** for input parsing and **`render()`** / **`render_gif()`** for drawing. The API reference lists each mode's supported requests; shared style settings can also be supplied through `RenderConfig`. Results display inline in Jupyter automatically.

See also the [auto-generated API reference](api/core.rst) for docstrings and type signatures, and the runnable [`examples/examples.ipynb`](https://github.com/aligfellow/xyzrender/blob/main/examples/examples.ipynb) notebook.

GIF rendering uses processes when the entrypoint supports them. On spawn-based
platforms, calls supplied through stdin render serially. In saved Python scripts,
put GIF calls inside `if __name__ == "__main__":` to prevent spawned workers from
running the script's rendering calls again.

## Loading molecules

`load()` parses a file and returns a `Molecule` object. Pass it to `render()` to avoid re-reading the file on every call. You can also pass a path string directly to `render()` as a shorthand.

```python
from xyzrender import load, render

mol = load("caffeine.xyz")
render(mol)                          # displays inline in Jupyter
render(mol, output="caffeine.svg")   # save as SVG
render(mol, output="caffeine.png")   # save as PNG

# Short-form: pass a path directly (re-parses each time)
render("caffeine.xyz")
```

`load()` establishes the source geometry and settings used by later renders.
Internal preparation trusts this loaded source; it does not reconstruct and
revalidate the source at each handoff.
Use API operations on loaded models to keep their geometry, cell and attached
volumes in the same frame. For geometry edited outside the API, construct a new
`Molecule(graph=graph, cell_data=cell_data)` from independently owned raw data to
declare a new source. Rendering keeps the caller's model unchanged.

Open text files, `io.StringIO` and `sys.stdin` can also be passed to `load()`:

```python
from io import StringIO

mol = load(StringIO("1\ncharge=-1 multiplicity=1\nCl 0 0 0\n"))
render(mol)
```

Text streams accept one XYZ frame or bare `symbol x y z` / atomic-number
lines in Angstrom. Counted XYZ retains its comment's charge, spin, lattice and
origin just like a file. Bare lines retain the existing QM-style state hints
and default singlet. Explicit nonzero `charge` and non-`None` `multiplicity`
override those values. Loading starts at the current stream position, consumes
only the first counted XYZ frame, and leaves the stream open. Bare lines read
to the end. TS analysis, SMILES, ensembles and trajectories require their
existing path/object inputs rather than streams. The CLI's piped input uses
this same admission route; the loaded model can be reused for static and
rotation output without reading the stream again.

Use `load(..., unwrap=True)` to reassemble periodic molecules before their
chemistry is built. This applies to ordinary structures, ensembles and every
retained trajectory frame. Existing loaded models can still request physical
unwrapping through `render(..., unwrap=True)` or `render_gif(..., unwrap=True)`.

### Load-time vs render-time options

The CLI runs everything in one command, but the Python API separates **parsing** from **drawing**:

* **`load()` options** change how the file is *parsed* and must be passed to `load()`:
  `smiles`, `charge`, `multiplicity`, `kekule`, `rebuild`, `mol_frame`, `bohr`, `quick`,
  `ts_detect` (`--ts`), `ts_frame`, `nci_detect` (`--nci`), `cell` (`--cell`),
  `trajectory`, `var_atoms`, `vibration_mode`, `vibration_frames`, and all `ensemble*` options (`--ensemble`, `--ensemble-color`, `--align-atoms`, `--max-frames`, …).
* **`render()` / `render_gif()` options** change how the parsed molecule is *drawn* — everything else
  (styling, bond rules, surfaces, overlays, hulls, annotations, output).

Passing a path directly to `render("mol.xyz", …)` is shorthand for `render(load("mol.xyz"), …)` **with default
loading** — so it only accepts render-time options. If you need any load-time option, call `load()` first:

```python
mol = load("ts.out", charge=1, ts_detect=True)   # load-time options here
render(mol, mo=True, background="black")          # render-time options here
```

### Loading options

Use `load()` keyword arguments for non-default loading behaviour:

```python
mol = load("ts.out", ts_detect=True)            # detect TS bonds via graphRC
mol = load("mol.xyz", nci_detect=True)          # detect NCI interactions
mol = load("mol.xyz", nci_detect="hb,pi")       # select NCI groups
mol = load("mol.sdf", mol_frame=2, kekule=True) # SDF frame + Kekule bonds
mol = load("CC(=O)O", smiles=True)              # SMILES → 3D (requires rdkit)
mol = load(rdkit_mol)                           # RDKit Mol w/ embedded confs; ensemble=True overlays all
mol = load("POSCAR")                            # VASP/QE/SIESTA/ABINIT auto-detected
mol = load("caffeine_cell.xyz", cell=True)      # extXYZ Lattice= header
mol = load("mol.xyz", quick=True)               # skip BO detection (faster, use with bo=False)
```

NCI detection uses the admitted chemical graph. Supplied file bonds and formal
charges remain authoritative unless rebuilding is requested. NCI detection
suppresses an explicit `quick=True` shortcut, but periodic format defaults still
apply; it does not promise an additional bond-order or charge-perception pass
for those formats. The [architecture guide](architecture.md) describes the
ownership boundary.

Loaded contacts are reference annotations. Static and fixed-scene GIF output
retain surviving reference annotations through views and atom selection. Omitting
a participant or required centroid omits its contact. Stored NCI distances,
angles and scores describe the reference detection. After a genuine
conformational edit, request new analysis
with `detect_nci=` rather than treating those measurements as current geometry.
The CLI `--nci` option admits this reference intent once for both outputs.

## Render options

Render-time CLI flags are available as keyword arguments to `render()`:

Automatic NCI detection can also be requested at render time without changing the loaded molecule. `True` selects all interactions; exact xyzgraph type names or the `hb`, `pi`, and `ion` groups can be supplied as a comma-separated string or list. `render_gif()` accepts the same `detect_nci` values.

```python
render(mol, detect_nci="hbond")
render(mol, detect_nci=["hb", "pi"])
render_gif("trajectory.xyz", gif_trj=True, detect_nci="ion")
```

Use either `cmap={atom: value}` or `bond_cmap={(atom_i, atom_j): value}` for one scalar property per scene; combining them, including through `RenderConfig`, raises `ValueError`. Atom indices are 1-based in these arguments. Explicit bond pairs create missing bonds on the render-owned molecule. Both map types use the same `cmap_range`, `cmap_palette`, `cmap_symm` and `cbar` controls; ordinary styling of the other atoms or bonds remains available.

### Styling

`config=` accepts a built-in preset name, a path to your own JSON file, a mapping using the same JSON preset schema, or a pre-built `RenderConfig` from [`build_config()`](#reusing-a-style-config). This applies to both `render()` and `render_gif()`.

```python
render(mol, config="flat")                                     # built-in preset
render(mol, config="paton", transparent=True)                  # preset + transparent bg
render(mol, config="./my_style.json")                          # custom JSON file
render(mol, config="./my_style.json", hy=True)                 # kwargs override file values
render(mol, config={"atom_scale": 1.5})                       # raw preset definition
render(mol, bond_width=8, atom_scale=1.5, background="#f0f0f0") # individual overrides (no preset)
render(mol, hide_bonds=True)                                   # hide all bonds
```

See [Building a custom preset](configuration.md#building-a-custom-preset) for the JSON schema and `regions` layering.

Preset names, JSON files and mappings inherit the default preset and use the
API's context-dependent defaults, including showing hydrogens in an ensemble.
A pre-built `RenderConfig` retains its explicit settings. Render calls own
their working configuration; a caller's mapping or `RenderConfig` is not mutated.

Named atom requests such as `vdw`, `hy`, `atom_opacity`, `ts_bonds` and
`nci_bonds` use **1-indexed source atoms**, including after `only` or
`exclude`. Indexed fields inside a preset or pre-built configuration retain
their **0-indexed configuration** convention; overlay fields are local to the
overlay. These are separate conventions, so converting a raw source request
to a preset field yourself can change its meaning after filtering.

For `vdw`, `True` (or the legacy empty list) selects all atoms, `False` turns
spheres off, and `None` preserves the preset. A valid string selector that
matches no atoms selects none. An empty string is invalid; the CLI's bare
`--vdw` flag passes `True`.

### Bond display rules

Selectively hide or add bonds using element categories, element symbols,
pi-coordination, or atom indices.  Specs are **1-indexed**.

These rules apply to static, rotation, trajectory, vibration and diffuse
output. NCI detection and hydrogen/stereo decisions use the scientific
topology before display bonds are removed, added or replaced by haptic
centroids. Explicit TS/NCI and bond-map pairs are drawn afterward.

```python
render(mol, unbond=["M-L"])                   # hide all metal-ligand bonds
render(mol, unbond=["sbm"])                   # hide all s-block metal bonds (Li, Na, K, etc.)
render(mol, unbond=["M-het"])                 # hide metal-heteroatom (not C, not H)
render(mol, unbond=["M-pi"])                  # hide metal pi-coordination (ferrocene-like)
render(mol, unbond=["pi"])                    # hide all pi-coordination bonds 
render(mol, unbond=["Fe-C"])                  # hide iron-carbon bonds specifically
render(mol, unbond=["Li"])                    # hide all bonds from lithium atoms
render(mol, unbond=["2"])                     # hide all bonds from atom 2
render(mol, unbond=["1-3"])                   # hide bond between atoms 1 and 3
render(mol, unbond=["M-L"], bond=["2-5"])     # hide M-L but keep bond 2-5
render(mol, unbond=["sbm", "M-pi", "1-3"])    # multiple specs
```

Available categories:

* `M` — all metals
* `sbm` — s-block metals (Li, Na, K, Rb, Cs + Be, Mg, Ca, Sr, Ba)
* `L` — non-metals (or, when the graph has metals, atoms bonded to a metal)
* `het` — heteroatoms (not C, not H, not metal)
* `pi` — eta-coordination to aromatic rings
* `hal` — halogens (F, Cl, Br, I, At)
* `pnic` — pnictogens (N, P, As, Sb, Bi)
* `chal` — chalcogens (O, S, Se, Te, Po)
* `noble` — noble gases (He, Ne, Ar, Kr, Xe, Rn)
* `triel` — group 13 (B, Al, Ga, In, Tl)
* `tetrel` — group 14 (C, Si, Ge, Sn, Pb)

Any element symbol also works (`Fe`, `Li`, `O`, etc.).  Tokens are
case-insensitive (`hal` ≡ `HAL`).  Combine with commas (`"hal,chal"`).
NCI and TS overlay edges are never removed by rules.

### Haptic centroid bonds

Replace the fan of individual metal-to-ring bonds with a single dotted bond
from the metal to the ring centroid:

```python
render(mol, haptic=True)
```

### Hydrogen visibility

Atom indices are **1-indexed**.

```python
ethanol = load("ethanol.xyz")
render(ethanol, hy=True)            # show all H
render(ethanol, no_hy=True)         # hide non-essential H
render(ethanol, hy=[7, 8, 9])       # show specific H atoms
```

Hydrogens bonded to R/S point stereocenters remain visible automatically, as
do hydrogens referenced by explicit TS or NCI bonds.

### Atom filtering

Use `only=` or `exclude=` to remove atoms from the render-time graph before
orientation, canvas fitting, bond rules, annotations, hulls, and overlays are
resolved. Selectors use the same grammar as `highlight` and remain based on
the original input atom numbering after filtering.

```python
salt = load("salt.xyz")
render(salt, only="1-24")        # render one component of a salt
render(salt, exclude="Na,Cl")    # remove counterions
render(salt, exclude=["25-40"])  # repeatable/list form
```

Incident bonds are removed with excluded atoms. Cube/surface fields
(`mo`, `dens`, `esp`, `nci`) are not cropped by atom filtering.

### Overlays

```python
render(mol, vdw=True)               # vdW spheres on all atoms
render(mol, vdw=[1, 3, 5])          # vdW spheres on specific atoms
render(mol, ts_bonds=[(1, 6)])      # manual TS bond (1-indexed)
render(mol, ts_color="dodgerblue")  # color for dashed TS bonds
render(mol, nci_bonds=[(2, 8)])     # manual NCI bond (1-indexed)
render(mol, nci_color="teal")       # color for dotted NCI bonds
render(mol, nci_element=True)       # split-half atom colour on NCI/haptic dots (off by default; on in pmol/btube/tube/mtube)
render(mol, ts_element=True)        # same, for TS dashes (off by default; needs a by_element preset)
render(mol, ts_dash="2.0,1.5")      # (length, gap) as bond_width multiples (default 1.2,2.2). Tuple also OK.
render(mol, ts_width=0.5)           # TS line width as a bond_width multiple (default 1.2)
render(mol, nci_dash=(0.2, 1.5))    # NCI/haptic (length, gap) multipliers (default 0.08,2.0)
render(mol, nci_width=0.8)          # NCI/haptic line width as a bond_width multiple (default 1.0)
render(mol, idx=True)               # atom index labels ("C1", "N3", ...)
render(mol, idx="n")                # index only ("1", "3", ...)
render(mol, mol_color="gray")                            # flat color for all atoms + bonds
render(mol, highlight="1-3,7")                           # highlight atoms 1-3 and 7 (orchid)
render(mol, highlight="C,N")                             # element symbols / categories ("M", "het", ...)
render(mol, highlight=[1, 2, 3, 7])                      # 1-indexed list
render(mol, highlight=[("1-5", "blue"), ("10-15", "red")])  # multi-group with colors
render(mol, highlight=["1-5", "10-15"])                  # multi-group, auto-colors from palette
render(mol, mol_color="gray", highlight="1-5")           # gray base + orchid highlight on top
render(mol, dof=True)                                   # depth-of-field blur
render(mol, dof=True, dof_strength=6.0)                 # stronger blur
```

### Structural overlay

```python
mol1 = load("isothio_xtb.xyz", charge=1)
mol2 = load("isothio_uma.xyz", charge=1)
render(mol1, overlay=mol2)                         # overlay mol2 onto mol1
render(mol1, overlay=mol2, overlay_color="green")  # custom overlay color
render(mol1, overlay=mol2, align_atoms=[1, 2, 3])  # explicit 1-indexed overlay subset
render(mol1, overlay=mol2, align_atoms="M,L")      # metal + coord shell (organometallic)
render_gif(mol1, overlay=mol2, gif_rot="y")        # spinning overlay GIF
```

For both overlays and ensembles (`load(..., ensemble=True, align_atoms=[1, 2, 3])`),
`align_atoms` uses **1-indexed** atom numbers whether given as a list (`[1, 2, 3]`)
or a selector string (`"1-3"`). Symbol/category strings (`"M,L"`, `"Fe,P"`, …)
resolve separately on each graph.

Symbol specs allow different atom ordering between structures. Metal-containing
specs run metal-fragment overlay so paired metals coincide exactly; non-metal
specs use MCS + K-subset Kabsch and pick the lowest-RMSD candidate.

See [Structural Overlay](examples/overlay.md) and [Conformer Ensemble](examples/ensemble.md) for more.

### Protein rendering (PDB / mmCIF)

PDB and mmCIF structures with ≥12 amino-acid residues are auto-detected on `load()` (override with `load(..., protein=True|False)`):

```python
prot = load("7rpz.pdb", nci_detect=True)
render(prot, surf=True)                                               # default SS cartoon + back lightgray @ 0.35 SES
render(prot, protein_color="batlow", surf=True, surf_color="hydrophobicity")
render(prot, protein_color="lightgray", highlight=[("A:12,A:61", "crimson")])  # residue ribbon + sidechain highlight
render("dimer.pdb", surf=True, surf_color="chain", surface_style="creased", protein_opacity=0.0, surf_opacity=0.95)
render(
    prot,
    focus="6IC",
    pocket=4.0,
    pocket_labels=True,
    ligand_color="teal",
    surf=True,
    sidechain_blend=True,                                             # False restores full-CPK pocket heteroatoms
)
render(prot, overlay="af_kras.pdb", protein_color="goldenrod", overlay_color="plddt", surf=True)
render(prot, focus="GDP", pocket=4.0, surf=True, nci=("kras_dens.cube", "kras_grad.cube"))
render_gif(prot, focus="6IC", pocket=4.0, ligand_color="teal", surf=True, gif_rot="y", output="pocket.gif")
```

See [Protein Rendering](examples/protein.md) for the full flag and selector reference.

### Annotations

```python
render(mol, labels=["1 2 d", "1 2 3 a"])   # inline spec strings
render(mol, label_file="annot.txt")         # bulk annotation file
render(mol, labels=[["1", "Hello world"]]) # tokenized custom text
```

Raw labels and stereo requests bind to the owned, filtered primary reference
before ensemble or cell expansion. Raw label indices still refer to original
1-indexed source atoms after filtering. They do not label each replica separately.
Applicable GIF modes accept the same requests, along with `vdw`, `atom_opacity`,
`idx` and manual `nci_bonds`. Annotation text and measured values remain a
reference snapshot during motion; they are not remeasured per frame. A frame
with a missing anchor omits that annotation. Metal hiding remaps retained
anchors and omits annotations whose anchors were removed.

See [Annotations](examples/annotations.md) for the full spec syntax.

### Atom property colormap

`cmap` accepts a `{1-indexed atom: value}` dict or a path to a two-column file. Atoms absent from the mapping are drawn white.

```python
render(mol, cmap={1: 0.5, 2: -0.3}, cmap_range=(-1.0, 1.0))
render(mol, cmap="charges.txt", cmap_symm=True)   # symmetric range about 0
```

See [Atom Property Colormap](examples/cmap.md) for details on file format, palettes, and the colorbar.

### Surfaces (cubes, molecular envelopes & voids)

```python
from xyzrender import compute_void, load, render

mol_cube = load("caffeine_homo.cube")
render(mol_cube, mo=True)                                          # MO lobes
render(mol_cube, mo=True, iso=0.03, cube_color=("maroon", "teal"), rot="x:-35,y:20")

dens_cube = load("caffeine_dens.cube")
render(dens_cube, dens=True)                       # density isosurface
render(dens_cube, esp="caffeine_esp.cube")         # ESP mapped onto density
render(dens_cube, nci="caffeine_grad.cube")        # NCI surface
render(load("phenol_di-sl2r.cub"), nci="phenol_di-dg_inter.cub", iso=0.005)  # high_field surface

# Generic cube / cube-map, molecular envelope, and internal cavity
render("caffeine.xyz", surf=True, surf_color="steelblue", surf_opacity=0.7)
cage = load("pd_cage.xyz", quick=True)
render(cage, only="1-138", surf=True, surf_layer="back", surf_opacity=0.25, void=True, void_opacity=0.7)
cavity = compute_void(cage, atoms="1-138")
render(cage, only="1-138", cube=cavity.cube, iso=0.0, cube_map=prop_cube, cmap_palette="vik", cbar=True)
```

See [Molecular Orbitals](examples/mo.md), [Electron Density and ESP](examples/dens_esp.md), and [NCI Surface](examples/nci_surf.md).

### Convex hull

```python
render(mol, hull=[1, 2, 3, 4, 5, 6],
       hull_color="steelblue", hull_opacity=0.35)
render(mol, hull="rings", hull_color="teal")       # auto-detect aromatic rings
render(mol, hull="metals")                         # metal coordination polyhedra
render(mol, hull="metals", hide_metals=True)       # polyhedra without metal atoms
```

Static renders and rotation GIFs detect hulls before global bond-display rules
and metal hiding. For example, `unbond=["M-L"]` hides the bonds while retaining
the coordination polyhedron. With an overlay, `hide_metals=True` applies to
both molecules after composition.

Periodic face and pore detection uses the unexpanded unit cell; hull indices
and colours follow the displayed replicas. An explicit `hull=` request
overrides a pre-built configuration in both rendering modes.

See [Convex hull, metal polyhedra, faces & pores](examples/hull.md) for multi-subset hulls and all options.

### Crystal / periodic structures

For structures with a unit cell (loaded with `cell=True` or auto-detected from VASP/QE/CIF/…), `render()` accepts the crystal display kwargs that mirror the CLI flags: `supercell=(m, n, l)`, `ghosts=`, `ghost_opacity=`, `cell_color=`, `cell_width=`, `axis=`, and `unwrap=`.

```python
mol = load("caffeine_cell.xyz", cell=True)
render(mol, unwrap=True)                 # reassemble molecules split across boundaries
render(mol, supercell=(2, 2, 1))         # 2×2×1 supercell with ghost atoms
```

`unwrap=True` moves atoms by integer lattice translations so each molecule is drawn whole, anchoring every molecule at the image where most of its atoms already sat (it is **not** a centre-of-mass wrap). Ghost (periodic-image) atoms default off when `unwrap` is on, since molecules are already contiguous. Fully-connected frameworks (ionic or covalent networks) have no discrete molecules to reassemble and are left unchanged, with a warning. Use this option for loaded models; the CLI `--unwrap` flag forwards here. The standalone `xyzrender.crystal.unwrap_molecules(graph, cell_data)` transform is for independently owned raw graphs. Declare its result as a new `Molecule(graph=graph, cell_data=cell_data)` before rendering.

## Reusing a style config

For a single render, pass `config=` to `render()` directly — `render(mol, config="paton")` and `render(mol, config="./my_style.json")` both work without any helper. Use `build_config()` only when you want to build the styling **once** and reuse it across many renders:

```python
from xyzrender import build_config, render, render_gif

cfg = build_config("flat", atom_scale=1.5, gradient=False)        # built-in + tweaks
cfg = build_config("./my_style.json")                              # custom JSON file
cfg = build_config("./my_style.json", bond_color="steelblue")     # custom file + tweaks

render(mol1, config=cfg)
render(mol2, config=cfg, ts_bonds=[(1, 6)])     # per-render overlay on shared style
render_gif("mol.xyz", gif_rot="y", config=cfg)
```

For fields not exposed as `build_config()` kwargs (`vdw_interlocking`, `skeletal_label_color`, the `overlay` block, …), set them in your JSON file or mapping, or edit the `RenderConfig` directly afterwards. Explicit render style kwargs override matching fields for every config form, including a pre-built `RenderConfig`; omitted kwargs preserve the base. For example, `render(mol, config=cfg, surface_style="mesh")` changes that render without changing `cfg`. Named source requests still bind at render time. An omitted `cmap_palette` preserves the base palette.

Manual TS pairs take precedence over automatic TS detection, including pairs
supplied by a preset. Passing `ts_bonds=[]` explicitly suppresses detection.
In the CLI, an omitted `--ts-bond` or `--nci-bond` preserves preset pairs;
an explicitly empty value clears them.

## Geometry measurements

`measure()` returns bonded distances, angles, and dihedrals as a dict. It does not render anything. Atom indices in the output are **0-indexed**.

```python
from xyzrender import measure

data = measure(mol)                    # all measurements
data = measure("mol.xyz")             # also accepts a path
data = measure(mol, modes=["d", "a"]) # distances and angles only

for i, j, d in data["distances"]:
    print(f"  {i+1}-{j+1}: {d:.3f} Å")
```

## Saving geometry

`Molecule.to_xyz()` writes the structure to an XYZ file. Ghost atoms are excluded. If the molecule has `cell_data` (loaded with `cell=True` or `crystal=...`), the output is extXYZ with a `Lattice=` header so it can be reloaded directly.

```python
mol = load("CC(=O)O", smiles=True)
mol.to_xyz("acetic_acid.xyz")                            # plain XYZ
mol.to_xyz("acetic_acid.xyz", title="acetic acid")       # with comment line

mol_cell = load("caffeine_cell.xyz", cell=True)
mol_cell.to_xyz("out.xyz")                               # extXYZ with Lattice= header
```

## Interactive orientation

`orient()` opens the 3D viewer ([**v**](https://github.com/briling/v)) so you can rotate a molecule manually, then locks the orientation for subsequent `render()` calls:

```python
from xyzrender import orient

mol = load("caffeine.xyz")
orient(mol)        # opens viewer — rotate, close to confirm
render(mol)        # renders in the manually chosen orientation
```

Requires `pip install xyzrender[v]` (Linux only).

Viewer output changes geometry and orientation while retaining the loaded
chemistry settings and declared topology. If the viewer wraps atoms across a
periodic cell, the returned coordinates become the new physical source; a
previously attached volume is no longer compatible with that non-rigid change.
Contact annotations are retained: periodic wrapping need not change the physical
interaction. Use an explicit `detect_nci=` render request to reanalyse the returned
geometry when that is intended.

## Orientation reference

Use `ref=` to save or load a reference orientation for consistent batch rendering:

```python
mol1 = load("homo.cube")
render(mol1, mo=True, ref="reference.xyz")   # first call saves oriented positions

mol2 = load("lumo.cube")
render(mol2, mo=True, ref="reference.xyz")   # subsequent calls Kabsch-align to the reference
```

When the reference file exists, `orient=True` is ignored — the reference is the orientation.

## GIF animations

```python
from xyzrender import render_gif

render_gif("caffeine.xyz", gif_rot="y")           # rotation GIF
render_gif("ts.out", gif_ts=True)                  # TS vibration GIF
render_gif("ts.out", gif_ts=True, ts_bonds=[(1, 6)])  # skip auto-detection; use this TS bond
render_gif("frequency.out", gif_vib=7)             # normal mode 7 (zero-based)
render_gif("frequency.out", gif_vib=7, vib_scale=2.0)  # amplify its displacement
render_gif("frequency.out", gif_vib=7, vib_label=True)  # label with calculated frequency
render_gif("traj.xyz", gif_trj=True)               # trajectory GIF
render_gif("mep.xyz", gif_trj=True, trj_bonds=True)  # re-detect bonds per frame
render_gif("growth.xyz", gif_trj=True, var_atoms=True)  # allow differing atom counts
render_gif("mol.xyz", gif_rot="y", config=cfg)     # with shared style config

# Diffuse / assembly GIF
render_gif("caffeine.xyz", gif_diffuse=True)
render_gif("caffeine.xyz", gif_diffuse=True, diffuse_noise=0.5, diffuse_bonds="hide")
render_gif("caffeine.xyz", gif_diffuse=True, gif_rot="y", diffuse_rot=90)
render_gif("caffeine.xyz", gif_diffuse=True, anchor="1-5,8")

# Surface in rotation GIF (cube file)
mol_cube = load("caffeine_homo.cube")
render_gif(mol_cube, gif_rot="y", mo=True, output="homo_rot.gif")
```

Fixed rotation, bounce and diffuse motion also accept exactly 3-digit Miller
indices through `gif_rot` (or the axis in a `gif_bounce` tuple) when the prepared
scene has a unit cell. Vibration and trajectory motion support Cartesian axes only.

Diffuse animation uses the same prepared reference scene as static rendering
and rotation: reference views, ensemble composition and cell expansion happen
before noise and fading. Overlay and surface requests are unsupported in
diffuse mode. Pore geometry remains a fixed reference snapshot during motion.
Displayed atoms, including periodic images and derived centroids, move
independently. This is illustrative motion; contacts and periodic equivalence
are not recomputed during the scatter.

Static rendering and rotation/bounce GIFs support `cube=`, `cube_map=`, `mo=True`,
`dens=True`, `esp=`, `nci=`, `surf=`, and `void=`. Cube-backed wrappers require an
attached cube (or an external `cube=` path) and raise `ValueError` without one. They
share parameter defaults, explicit overrides (e.g. `surface_style="flat"`, `rot=`),
and the retained source-to-volume pose. Rotation
keeps its own fixed viewport and contour bounds, so its frames need not match a
separately fitted static image pixel for pixel.

Normal-mode GIFs use one equilibrium center for orientation and rotation, so camera transforms preserve the vibrational displacements. Use `ref="reference.xyz"` to save or reload a reference orientation for vibration, trajectory, or rotation GIFs. An explicit reference takes precedence over automatic PCA orientation.

Load a generated vibration once to use its actual reference for both preview
and animation, with the same charge, spin, cell and source camera:

```python
mode = load("frequency.out", vibration_mode=7, vibration_frames=32)
render(mode, output="mode7.svg")
render_gif(mode, gif_vib=7, output="mode7.gif")

ts = load("reaction.xyz", vibration_mode=0, ts_detect=True, nci_detect="hb")
render_gif(ts, gif_ts=True, output="reaction.gif")
```

File inputs to `render_gif()` use this same admission. A loaded vibration
retains its generated coordinates and frequencies; rendering does not read
the file or generate them again. The mode and any explicit `vib_frames` must
match the load request. XYZ supplies its own frames, with fixed ordered atom
identities and chemistry settings; use trajectory mode for changing chemistry.
Each frame retains its own cell and Origin. A cell declared by TS analysis
supplies a default only where that same source has no per-frame cell.
Periodic sources share the static bond-display policy in GIF output.

QM inputs retain graphRC's released file interface, including native ORCA
mode selection and fallback. Initial loading can reread QM data; reusing the
loaded model avoids further parsing or generation during rendering.

For automatic TS analysis use mode zero and `ts_detect=True`. For manual TS
bonds, omit `ts_detect` and pass `ts_bonds=` to rendering. Load a normal mode
separately from an automatically analysed TS preview. The CLI also keeps these
as separate requests when combining `--ts` with `--gif-vib N`.

Load a trajectory once to reuse its admitted frame data and loading options for
the preview and animation:

```python
trajectory = load("traj.xyz", trajectory=True, charge=1, multiplicity=2)
render(trajectory, output="preview.svg")
render_gif(trajectory, gif_trj=True, output="trajectory.gif")
```

`load(..., trajectory=True)` retains every frame's canonical coordinates,
cell and chemistry settings. `var_atoms=True` permits different atom counts
at loading; later renders trust that admission. The default reference is the
first XYZ frame or RDKit conformer, and the last QM geometry. Select another
with `reference_frame=` when loading. Trajectory and ensemble loading are
separate modes.

Variable-count frame rows do not identify persistent atoms across reordered or
inserted atoms. Unlike annotations with absent anchors, manual TS/NCI and bond
colormap pairs require both endpoints in every frame and raise if either is
absent. A missing edge between present endpoints is created when requested.

Passing a path to `render_gif(..., gif_trj=True)` uses this same loader with
default loading options. An external `reference_graph` controls orientation
and carries TS/NCI annotations; it does not override frame charge or spin.
Known API views retain their rotation directly, while trajectory motion keeps
the existing policy of rotating each frame about its own center. `unwrap=True`
normalizes all retained frames before chemistry-dependent preparation.
An independent TS-analysis reference cannot be rebuilt through periodic unwrap
when its retained file geometry changes.
Vibration admission requires a file for generating displacements and
frequencies. Automatic analysis uses graphRC's public file-based interface;
the context read and scientific analysis can therefore read the same file.

Initial view preparation and incremental GIF rotation move vector origins and explicit pore centroids as
points, and vector directions and cell axes as directions, through the same
frame pose as the atoms. This applies to rotation, trajectory, vibration and
diffuse frames. Existing pore markers rotate with the frame; this does not
recompute pore geometry as a trajectory or diffuse structure changes shape.

## Return types

### SVGResult

`render()` returns an `SVGResult` object. In Jupyter it displays inline automatically.

```python
result = render(mol)
str(result)              # raw SVG string
result.save("out.svg")   # write to file
```

### GIFResult

`render_gif()` returns a `GIFResult` object. In Jupyter it displays inline automatically.

```python
gif = render_gif("mol.xyz", gif_rot="y")
gif.path                 # pathlib.Path to the GIF on disk
bytes(gif)               # raw GIF bytes
gif.save("copy.gif")     # copy to another path
```
