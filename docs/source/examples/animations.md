# Animations

All GIF output defaults to `{input_basename}.gif`. Override with `-go`.

> **Python.** Most `xyzrender` flags map 1:1 to keyword arguments on `render_gif()` (`--gif-rot y` → `gif_rot="y"`, `--gif-bounce 50,x` → `gif_bounce=(50, "x")`, `-go out.gif` → `output="out.gif"`). The `--anchor "1-5,8"` selector becomes `anchor="1-5,8"` or `anchor=[1, 2, 3, 4, 5, 8]`. `vdw=`, `atom_opacity=`, `idx=`, `labels=` and `stereo=` use the shared API request route. Named atom selections are 1-based; indexed configuration fields remain 0-based. Annotation text stays a reference snapshot during motion. See the [Python API guide](../python_api.md).
>
> ```python
> from xyzrender import render_gif
> render_gif("caffeine.xyz", gif_rot="y", output="caffeine.gif")
> render_gif("caffeine.xyz", gif_bounce=(50, "x"))
> render_gif("caffeine.xyz", gif_diffuse=True, anchor="1-5,8")
>
> # vdW spheres on source atoms 84–169 in a TS + rotation GIF
> render_gif("bimp.out", vdw="84-169", gif_ts=True, gif_rot="y")
> ```

GIF framing measures completed frame geometry and appearance using the same
footprint as static rendering, including atom radii, stroke/bond outlines,
vector endpoints and label
allowances, visible cells and applicable surfaces. The mode's fixed camera
center remains separate from its physical motion pivot; rotating bounds retain
the full axis orbit.

Scientific preparation runs once per frame. Prepared drawing scenes use
temporary disk storage between fitting and painting, cleaned on completion or
failure. This keeps all render graphs out of parent memory; PNG frames are
still retained for GIF encoding.

## Rotation GIF

| Rotation (y) | Rotation (xy) |
|-------------|--------------|
| ![Rotation (y)](../../../examples/images/caffeine.gif) | ![Rotation (xy)](../../../examples/images/caffeine_xy.gif) |

```bash
xyzrender caffeine.xyz --gif-rot -go caffeine.gif        # y-axis (default)
xyzrender caffeine.xyz --gif-rot xy -go caffeine_xy.gif  # xy axes
```

Available rotation axes: `x`, `y`, `z`, `xy`, `xz`, `yz`, `yx`, `zx`, `zy`. Prefix `-` to reverse (e.g. `-xy`).
Fixed rotation, bounce and diffuse motion also accept exactly 3-digit Miller
indices (e.g. `111`) when the prepared scene has a unit cell, using its prepared
lattice direction. Vibration and trajectory motion support Cartesian axes only.

Control speed and length:

```bash
xyzrender caffeine.xyz --gif-rot --gif-fps 20 --rot-frames 60 -go fast.gif
```

## Bounce GIF

```{image} ../../../examples/images/caffeine_bounce_50.gif
:width: 50%
:alt: Bounce animation (caffeine, 50 degrees)
```

```bash
xyzrender caffeine.xyz --gif-bounce 50 -go caffeine_bounce_50.gif
```

`--gif-bounce DEG[,AXIS]` starts at the original orientation, then rotates to
`+DEG`, back through `0`, and to `-DEG` on the rotation axis (`y` by default).
Append an axis after a comma to override:

```bash
xyzrender caffeine.xyz --gif-bounce 50,x -go caffeine_bounce_x50.gif
```

## TS vibration

| TS vibration (mn-h2) | TS + rotation (bimp) |
|---------------------|---------------------|
| ![TS vibration (mn-h2)](../../../examples/images/mn-h2.gif) | ![TS + rotation (bimp)](../../../examples/images/bimp.gif) |

```bash
xyzrender mn-h2.log --gif-ts -go mn-h2.gif
xyzrender bimp.out --gif-rot --gif-ts --vdw 84-169 -go bimp.gif
```

Use `--ts-bond` to skip automatic TS identification and provide a manual selection:

```bash
xyzrender mn-h2.log --gif-ts --ts-bond "1-2" -go mn-h2.gif
```

## Vibrational transitions

Animates vibrational transitions using normal modes from frequency calculations:

```bash
xyzrender frequency.out --gif-vib 7 -go mode7.gif
xyzrender frequency.out --gif-vib 7 --vib-scale 2.0 -go mode7_large.gif
xyzrender frequency.out --gif-vib 7 --vib-label -go mode7_labelled.gif
```

Normal-mode amplitudes are normalized to a 0.25 Å RMS peak displacement
across active atoms (those reaching at least 10% of the largest peak
displacement). `--vib-scale` multiplies this amplitude; a cap keeps bonded
atom centers at least 0.05 Å apart.

Mode indices are zero-based in the parsed frequency list. Imaginary frequencies
are rejected by `--gif-vib`; use `--gif-ts` for a transition-state animation.
`--vib-label` requires calculated frequency metadata and adds a separate header
above the complete frame, including any colorbar. Hydrogens are shown unless `--no-hy` is set.

One equilibrium center is used throughout normal-mode orientation and rotation.
The camera stays fixed over the complete cycle, including diagonal rotation
axes. `--ref reference.xyz` saves or reloads an orientation and takes precedence
over automatic PCA orientation.

## Trajectory

```{image} ../../../examples/images/bimp_trj.gif
:width: 50%
:alt: Trajectory animation
```

```bash
xyzrender bimp.out --gif-trj --ts -go bimp_trj.gif
```

```{note}
`--gif-ts` and `--gif-trj` are mutually exclusive.
```

For trajectories where connectivity changes (NEB-TS MEPs, reaction paths) add `--trj-bonds` to re-detect bonds per frame:

```{image} ../../../examples/images/sn2_trj_bonds.gif
:width: 50%
:alt: SN2 MEP with per-frame bonds
```

```bash
xyzrender sn2.v000.xyz --gif-trj --trj-bonds -go sn2_trj_bonds.gif
```

Trajectories with intentionally differing atom counts are rejected by default.
Add `--var-atoms` to accept them and rebuild the molecular graph for every frame:

```bash
xyzrender growth.xyz --gif-trj --var-atoms -go growth.gif
```

## Diffuse / assembly

```{image} ../../../examples/images/caffeine_diffuse.gif
:width: 50%
:alt: Diffuse assembly animation
```

```bash
xyzrender caffeine.xyz --gif-diffuse -go caffeine_diffuse.gif
```

```python
render_gif("caffeine.xyz", gif_diffuse=True, output="caffeine_diffuse.gif")
```

Existing bonds, including haptic replacements and explicit `bond=` additions,
follow the diffuse bond setting. A missing pair created by `ts_bonds=`,
`nci_bonds=` or `bond_cmap=` keeps its configured opacity during assembly;
restyling an existing bond preserves that bond's fading behavior.

Options:

```bash
xyzrender caffeine.xyz --gif-diffuse --diffuse-noise 0.5       # more noise
xyzrender caffeine.xyz --gif-diffuse --diffuse-bonds hide       # no bonds
xyzrender caffeine.xyz --gif-diffuse --diffuse-bonds show       # keep bonds visible
xyzrender caffeine.xyz --gif-diffuse --diffuse-forward          # scatter (forward) instead of assembly
xyzrender caffeine.xyz --gif-diffuse --anchor 1-5               # keep atoms 1–5 fixed
xyzrender caffeine.xyz --gif-diffuse --gif-rot                  # rotation (360°, y-axis)
xyzrender caffeine.xyz --gif-diffuse --gif-rot xy               # rotation around xy
xyzrender caffeine.xyz --gif-diffuse --diffuse-rot              # partial rotation (180°)
xyzrender caffeine.xyz --gif-diffuse --diffuse-rot 90           # partial rotation (90°)
```

```{note}
`--gif-diffuse` cannot be combined with `--gif-ts` or `--gif-trj`.
`--gif-rot` gives a full 360° rotation; `--diffuse-rot` overrides the angle.
```

## Combined

Most options can be combined:

| TS animation (rot + ts + vdW + NCI) | Trajectory (trj + NCI + vdW) |
|------------------------------------|------------------------------|
| ![TS animation (rot + ts + vdW + NCI)](../../../examples/images/bimp_nci_ts.gif) | ![Trajectory (trj + NCI + vdW)](../../../examples/images/bimp_nci_trj.gif) |

```bash
xyzrender bimp.out --gif-ts --gif-rot --nci --vdw 84-169 -go bimp_nci_ts.gif
xyzrender bimp.out --gif-trj --nci --ts --vdw 84-169 -go bimp_nci_trj.gif
```
