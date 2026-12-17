# Protein Rendering (PDB & mmCIF)

Render macromolecular `.pdb` and `.cif` / `.mmcif` structures directly to pure SVG 1.1, PNG, PDF, or 360° GIF — with zero BioPython or PyMOL dependencies. Files with ≥12 amino-acid residues are auto-detected as proteins (use `--no-protein` / `protein=False` to force atomistic rendering — e.g. for protein–DNA/RNA complexes, since ribbon mode renders polypeptide chains only and warns if non-protein `ATOM` chains are omitted — or `--protein` / `protein=True` on short peptides).

> **Python.** Every CLI flag maps 1:1 to `render()` and `render_gif()` kwargs (`--focus 6IC` → `focus="6IC"`, `--pocket` → `pocket=True`, `--sidechain-blend` / `--no-sidechain-blend` → `sidechain_blend=False`). See the [Python API guide](../python_api.md).

## Ribbons, surfaces & hydrophobicity

| Default cartoon | Back SES (`--surf`) | Palette + hydrophobicity SES |
|-----------------|---------------------|------------------------------|
| ![Default cartoon](../../../examples/images/7rpz_cartoon.svg) | ![Back SES](../../../examples/images/7rpz_surf.svg) | ![Hydrophobicity SES](../../../examples/images/7rpz_hydro.svg) |

```bash
xyzrender 7rpz.pdb -o 7rpz_cartoon.svg
xyzrender 7rpz.pdb --surf -o 7rpz_surf.svg
xyzrender 7rpz.pdb --protein-color batlow --surf --surf-color hydrophobicity -o 7rpz_hydro.svg
```

- `--protein-style`: `cartoon` (default α-helices, β-arrows, coils), `cylinders`, or `tube`.
- `--protein-color`: `auto` (secondary structure for 1 chain, per-chain palette for ≥2 chains), `ss`, `chain`, `rainbow`, `plddt` (AlphaFold/ESMFold confidence; auto-scales 0–1 or 0–100), `bfactor` (continuous crystallographic B-factor ramp), any continuous palette (`batlow`, `viridis`, `roma`, `vik`, …), a single CSS colour, or comma-separated chain colours.
- `--surf`: defaults to the protein polymer in the `back` layer (`lightgray` @ `0.35`). Pass an explicit selector (`--surf protein`, `--surf ligand`, `--surf 6IC`, `--surf all`, `--surf protein,ligand`) or `--surf-color hydrophobicity` (Kyte-Doolittle scale) / `--surf-color chain` (crisp per-chain categorical surface; pair with `--surface-style creased` for ink depth creases & subunit seams, and `--protein-opacity 0` for surface-only figures) / `--surf-layer front`.
- **Residue ribbon highlights (`--hl`)**: highlight catalytic or mutated residues directly on ribbons (and matching pocket side chains) with existing `--hl` syntax — e.g. `--protein-color lightgray --hl A:12,A:61 crimson --hl A:30-38 teal`.

## Active-site focus, pocket side chains & overlays

| Focused pocket + NCIs + labels + SES | Crystal vs AlphaFold pLDDT overlay |
|--------------------------------------|------------------------------------|
| ![Focused pocket](../../../examples/images/7rpz_pocket.svg) | ![AlphaFold overlay](../../../examples/images/7rpz_overlay_af.svg) |

```bash
xyzrender 7rpz.pdb --focus 6IC --pocket --nci --pocket-labels \
  --ligand-color teal --surf -o 7rpz_pocket.svg

xyzrender 7rpz.pdb --overlay af_kras.pdb \
  --protein-color goldenrod --overlay-color plddt --surf -o 7rpz_overlay_af.svg
```

- **`--focus [LIGAND]`**: PCA-orients the binding site toward the camera, crops the viewport, centres GIF rotation, and softens ribbon opacity to `0.65` (override with `--protein-opacity`). Non-focused bystander ligands remain softly styled as translucent tubes.
- **`--pocket [Å]` / `--sidechains SPEC`**: draws binding-pocket or explicit residues (`A:12,ASP128,10-15`) as sleek outlined tubes anchored to the ribbon centreline. Side-chain carbons match their parent ribbon and heteroatoms softly mute 50% toward the ribbon colour so the full-CPK ligand stands out (`--no-sidechain-blend` restores full CPK; `--hl sidechains COLOR` sets monochrome).
- **`--ligand-color COLOR` vs `--hl ligand COLOR`**: `--ligand-color` tints **carbons only** on the focused ligand (keeping O/N/S/P/halogens in CPK), whereas `--hl ligand COLOR` colours all ligand atoms uniformly.
- **Overlays**: protein + protein overlays Cα-align automatically (matching by residue key or sequence fallback); protein + ligand overlays (`--overlay pose.sdf` / multi-pose SDF/XYZ, repeatable) preserve receptor coordinates automatically without needing `--no-align`.
- **Volumetric cubes on proteins**: pair `--cube dens.cube --nci-surf grad.cube` (or `nci_surf=(dens_cube, grad_cube)` in Python) directly with `--focus`, `--pocket`, and `--surf`.

## Repeatable styling with JSON configs

All existing presets (`default`, `flat`, `pmol`, `mtube`, `paton`) compose directly with proteins, and any protein or surface field can be saved in a reusable JSON config:

```json
{
  "protein_color": "whitesmoke",
  "protein_opacity": 0.65,
  "protein_outline_width": 1.2,
  "surf_color": "lightgray",
  "surf_opacity": 0.35,
  "sidechain_blend": true
}
```

```bash
xyzrender any_complex.pdb --config pocket.json --focus LIG --pocket --nci --surf
```

## Quick flag reference

| Flag | Description |
|------|-------------|
| `--protein` / `--no-protein` | Force or disable protein ribbon parsing (default: auto ≥12 AA residues) |
| `--protein-style STYLE` | `cartoon` (default), `cylinders`, or `tube` |
| `--protein-color MODE` | `auto`, `ss`, `chain`, `rainbow`, `plddt`, `bfactor`, palette name, CSS colour, or comma list |
| `--protein-opacity F` | Ribbon opacity 0–1 (default: `1.0` full, `0.65` under `--focus`) |
| `--protein-outline-width [PX]` | Ribbon outline width in px (default: `1.5`; `0` = off) |
| `--protein-outline-color C` | Ribbon outline colour (default: `darkslategray`) |
| `--focus [LIGAND]` | Orient & zoom on ligand/active site (bare = all ligands, or resname e.g. `6IC`) |
| `--pocket [Å]` | Show binding-pocket side chains within cutoff (default: `4.0` Å; combine with `--nci`) |
| `--sidechains SPEC` | Explicit side chains (`A:12,ASP128,10-15`) |
| `--sidechain-blend` / `--no-sidechain-blend` | Softly mute side-chain heteroatoms 50% toward ribbon colour (default: on) |
| `--ligand-color COLOR` | Tint focused ligand carbons only (keeps O/N/S/P/halogens CPK) |
| `--pocket-labels` / `--no-pocket-labels` | Haloed residue labels on interacting pocket / explicit side chains |
