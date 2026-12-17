# Acknowledgements

The SVG rendering in xyzrender is built on and heavily inspired by [**xyz2svg**](https://github.com/briling/xyz2svg). The CPK colour scheme, core SVG atom/bond rendering logic, fog, and overall approach originate from that project.

- [Ksenia Briling (@briling)](https://github.com/briling) — [**xyz2svg**](https://github.com/briling/xyz2svg) and [**v**](https://github.com/briling/v)
- [Iñigo Iribarren Aguirre (@iribirii)](https://github.com/iribirii) — radial gradient (pseudo-3D) rendering from [**xyz2svg**](https://github.com/briling/xyz2svg)

The `paton` colour preset is inspired by the clean styling used by [Rob Paton](https://github.com/patonlab) through PyMOL ([gist](https://gist.github.com/bobbypaton/1cdc4784f3fc8374467bae5eb410edef)).

The interlocked-spheres rendering used by `--config vdw` and the `--vdw` overlay is adapted from [**CineMol**](https://github.com/moltools/CineMol) by David Meijer.

- D. Meijer, M.H. Medema and J.J.J. van der Hooft, *J. Cheminform.*, 2024, **16**, 58 ([DOI](https://doi.org/10.1186/s13321-024-00851-y)).

NCI surface example structures from [NCIPlot](https://github.com/juliacontrerasgarcia/NCIPLOT-4.2/tree/master/tests).

## Key dependencies

- [**xyzgraph**](https://github.com/aligfellow/xyzgraph) — bond connectivity, bond orders, aromaticity detection and non-covalent interactions from molecular geometry
- [**graphRC**](https://github.com/aligfellow/graphRC) — reaction coordinate analysis and TS bond detection from imaginary frequency vibrations
- [**cclib**](https://github.com/cclib/cclib) — parsing quantum chemistry output files (ORCA, Gaussian, Q-Chem, etc.)
- [**CairoSVG**](https://github.com/Kozea/CairoSVG) — SVG to PNG/PDF conversion
- [**Pillow**](https://github.com/python-pillow/Pillow) — GIF frame assembly
- [**resvg-py**](https://github.com/nicmr/resvg-py) — SVG to PNG conversion preserving SVG effects

Falls back to CairoSVG automatically (filters silently ignored). SVG output always contains the filters regardless.

## Optional dependencies

- [**rdkit**](https://www.rdkit.org/) — SMILES 3D embedding (`pip install 'xyzrender[smi]'`)
- [**ase**](https://wiki.fysik.dtu.dk/ase/) — CIF parsing, and ASE viewer integration (`pip install 'xyzrender[cif]'`)
- [**shelxfile**](https://github.com/dkratzert/ShelXFile) — SHELXL `.res`/`.ins` parsing (`pip install 'xyzrender[shelxl]'`)
- [**v**](https://github.com/briling/v) — interactive molecule orientation (`pip install 'xyzrender[v]'`, non-Windows only; included in `[all]` on Linux/macOS)

## Contributors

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

## License

[MIT](https://github.com/aligfellow/xyzrender/blob/main/LICENSE)
