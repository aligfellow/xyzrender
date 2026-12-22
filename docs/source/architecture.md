# Architecture

The API owns source admission, scientific preparation and rendering order. The
CLI translates command syntax into API requests and formats results. Selection
runs before measurement and the viewer. Measurements pass through `api.measure`
before the viewer; its table formatter does not recalculate geometry. Static/GIF
output then uses the selected model, including any later viewer edits.

## Owners and boundaries

| Owner | Input → guarantee |
|-------|-------------------|
| `api.load` and `readers` | Raw input → canonical Angstrom geometry, resolved state/cell intent and an actual chemical reference. Readers parse, construct chemistry and bind source geometry to models. Declared analysis graphs retain their chemistry. |
| `api.measure` and `measure._measure_graph` | Admitted graph + canonical modes → numeric result dict; the formatter only adds symbols, 1-based display labels and table text. |
| `config.build_config` and `build_render_config` | Preset/mapping/typed base + explicit overrides → owned working config. Normalize incoming layers once; preserve omitted typed values and share read-only assets. |
| `api._prepare_style_and_protein` and `scene._prepare_source_style` | Actual primary model + raw config/option groups → single config load, protein graph assembly, owned `RenderConfig` preferences, contextual defaults and bound primary-source indices. |
| `api._resolve_render_molecule` | Fixed-render input → owned working model, with source selection applied. Selection owns its result; otherwise this boundary copies the model. |
| `scene._finish_scene` | Admitted model/config → `PreparedScene` with separated `RenderConfig` preferences and runtime `SceneState`, in one fixed-scene feature order: reference, annotations, composition, hulls, appearance, visibility and view. |
| Dynamic GIF producers | Admitted frame sources → actual frame topology/contacts, followed by shared appearance and drawing conversion. |
| `appearance.bind_appearance` | Scientific graph + config → display bond rules, manual pairs, concrete atom/bond appearance and scalar legend. |
| `align` and `utils.RigidTransform` | Explicit view/motion → one transform for atom positions, cell origins/directions and attached geometry. |
| `cube` | Grid coordinates and a known pose → voxel positions, frame bounds and prepared grids. Paired NCI grids share a crop and refinement axes. |
| `cube_surfaces` | Bound volume and style → projected contours. Stills and rotations share NCI preparation. Rotation frames reuse one cache per bound surface. |
| `renderer.scene_bounds` and private paint workers | Finished drawing state → bounds, projection and output; no source loading, chemistry selection or camera inference. |

Core values, including `Molecule` and the scene records, live in `types`;
`utils` owns geometric math, `align` owns view operations, and `appearance` owns
explicit appearance binding. Public `xyzrender.Molecule` and `api.Molecule`
remain re-exports of the same class. These internal moves change module-qualified
serialization paths; they do not promise compatibility with earlier unpublished
model or worker pickles.

Vibration requests enter `readers.load_vibration_source`, which owns source
context admission and generated-frame correspondence. The API transports load
options rather than parsing that context independently. Raw GIF helpers retain
their explicit state defaults and skip file context. The released graphRC file
adapter still owns native ORCA mode selection, fallback and XYZ conversion;
QM loading can therefore parse both metadata and the provider's mode source.
This is one admission owner, not a promise of one physical file parse. Canonical
manual XYZ input reuses its admitted frames without provider generation.

Config precedence is resolved before source selectors bind. The CLI transports
raw preset definitions and omitted options; it does not fill in API defaults.
Fresh definitions receive mode fallbacks below their explicit fields. Typed
configs retain their values unless the caller overrides them. Source constraints,
such as suppressing bond orders for periodic/ensemble rendering, apply to both
parent and region styles after binding. Projection does not reinterpret these
decisions.

Fitting and paint consume the same bound atom and bond widths, including local
regions and structure overrides. A global width does not disable a positive
local bond width or an outline-only bond. Fitting reuses the drawable bond
selection; hidden bonds contribute no bond-width padding. Static and full-orbit GIF fits use `scene_bounds`; its padding
is conservative and retains hidden atoms, rather than measuring text or glow.
Primary atoms and selected VdW overlays both contribute to the footprint. The
overlay's independent outline width is bound once, retaining its global fallback.
Ball-and-stick outlines can precede atom discs; skeletal bonds have one emission
phase, independently of the configured atom scale.
An atom fill requests its SVG material when drawn. Only requested circle
materials receive shared definitions; interlock polygons keep their own geometry.

The API resolves saved-camera admission before source binding and settles the
automatic-view request before fitting. Fit policies choose physical atoms, TS
priority and minimum node count; they do not veto an explicit request because
the model already has a view. Dynamic producers retain their actual source pose
for cells and companions even when a new view is requested. Standalone public
surface helpers retain their own known-view default at that input edge.
Pure HKL pose calculation lives in `align`; the API and interactive viewer use
that owner rather than importing view mathematics from each other.

The retained values describe different data, rather than successive validity flags:

| Value | Responsibility |
|-------|----------------|
| `types.SourceInput` | Canonical builder input and charge/spin, connectivity, cell and detection intent. |
| `types.SourceFrame` | Full physical source atoms, current primary-node correspondence and known pose; filtering remaps correspondence without cropping the source. |
| `types.PreparedScene` | Owned model, reusable `RenderConfig` preferences, scalar legend, and runtime `SceneState` needed before projection. |
| `types.SceneState` | Per-render runtime geometry and computed surface/crystal/pore/protein payloads, kept separate from JSON-serializable `RenderConfig` preferences. |
| `types.ElementStyle` | Frozen subset of atom/bond drawing scalars carried on bound `AtomAppearance`/`BondAppearance` records, keeping per-node/edge appearance decoupled from `RenderConfig` and `SceneState`. |
| `types.SurfaceCache` | Typed operation-scoped cache shared across rotation GIF frames for refined cubes, active cells, lobe batches, cavity volumes, and frame bounds. |
| `renderer.DrawingScene` | Drawing graph, `RenderConfig`, legend, and `SceneState` with scientific metadata removed from the graph. This is the terminal worker input. |
| `BoundSurface` | Admitted scalar field, resolved parameters and known volume pose. |

## Trust and mutation

Source admission preserves supplied chemistry unless rebuilding is requested.
NCI detection uses that admitted chemistry; format-imposed quick construction
remains authoritative. It does not promise an extra charge-perception pass.

Validate new input and new joins at their boundaries: parsed files, declared
graphs, generated/reference correspondence, viewer geometry and attached volumes.
Ordinary rigid motion composes known poses; selection remaps known rows. Neither
operation rediscovers the source or refits its pose from atom coordinates.

Read-only means ownership, not deep immutability. Frozen containers can retain
mutable `MolData`, arrays or configs. Consumers share admitted assets and must
not mutate them; working graphs/cells are copied. API render calls preserve the
caller's model/config. Declare externally edited geometry with a new
`Molecule(graph=...)` so it receives a new source binding.

Static and fixed-GIF preparation enter with owned working geometry. The finisher
consumes that model instead of copying an already selected graph again. Dynamic
frame producers retain their own geometry ownership. This ownership boundary
precedes style validation; an invalid request can therefore fail during copying
before a later style error is reported.

Raw SVG, rotation and diffuse entrypoints also own their working graph/config/state
before applying a view. Callers that need changed coordinates should orient
explicitly. `compute_*_surface` helpers populate an optional `SceneState` and return
the computed surface object without mutating reusable `RenderConfig` preferences.
Raw vibration/trajectory adapters admit their limited file/frame inputs through
shared producers; they do not provide every API load or feature option.

## Mode policy

Static, rotation/bounce and diffuse use the fixed-scene finisher. Fixed motion
binds appearance once, then moves drawing geometry. Diffuse motion additionally
deforms display atoms and fades bonds; its reference cell and fixed companions
do not become a nonrigid physical simulation.

Frame preparation stores the exact scene whose footprint was measured; painting
consumes that scene without repeating scientific work. Fixed rotation reuses
its admitted pivot. Disk spooling bounds accumulated scene/contour storage,
not total RAM: source frames, concurrent workers and compressed PNGs remain in
memory, and Pillow retains normalized/delta frames while encoding.

Trajectory/vibration modes need actual frame chemistry/contact work before
drawing. They retain explicit centering policies: normal modes use the equilibrium
center, while trajectories retain their frame-centering policy. Annotation values
are reference snapshots. Dynamic atom filtering, periodic expansion and Miller
rotation remain unsupported; retained frame cells do not enable those features.

## Index domains

These are separate compatibility contracts; one index convention cannot replace them all.
Drawing graphs require contiguous integer IDs `0..n-1`; insertion order does
not define those IDs. Conversion to `DrawingScene` checks that domain once,
orders nodes by ID, and supplies those same rows to projection and fixed motion.
Diffusion generates its frames from that drawing graph. Graph priority pairs
are converted to full position rows before PCA applies its fit mask.
Noncontiguous external graphs can enter through
selection, which relabels them; unfiltered arbitrary graph keys remain unsupported.
Filtering preserves existing public labels, or integer input node IDs when no
labels were supplied, independently of insertion order. Physical frame rows
remain a separate correspondence and are not used to relabel user requests.

| Request/data | Domain |
|--------------|--------|
| `SourceFrame.nodes` | Current primary real-node ID → full physical source row. Display copies and dummy centroids are separate. |
| Named primary source requests / raw labels and property maps | User labels are 1-based; binding produces current node IDs. Scalar original-label maps keep the last duplicate; API style excludes dummy nodes, raw annotation readers can address them. |
| Set-valued selectors | Numeric strings honor original labels when present and retain every matching node. Categories use the supplied graph's topology. |
| Indexed preset / prebuilt `RenderConfig` fields | Concrete internal 0-based IDs; do not reinterpret them as raw source requests. |
| Generated crystal appearance origins | Private direct key to the primary input node, written during replication/ghost generation and consumed by appearance binding. Immediate ghost `source` links remain separate for face geometry. Re-admitting a graph as a primary clears old display origins on its owned copy. |
| Global numeric bond/unbond rules | 1-based original primary-source atom indices (replica-aware across supercells/ghosts via `STYLE_SOURCE`, scoped to primary `molecule_index == 0` on overlays), matching `--idx` and set selectors. |
| `radius_scale` | Resolves late on the composed graph, but numeric selectors still honor preserved original labels and can match multiple copies. |
| Explicit hull lists / diffuse anchors | Hull lists become current drawing IDs; anchors select final node-enumeration positions. Face/pore analysis retains the unit graph before tiling. |
| Overlay rules / manual TS pairs | Bond/unbond rules run before `show`. Manual TS pairs index the original pre-`show` overlay atoms (typed config 0-based, CLI 1-based) and are remapped after `show` filtering. |
| `align_atoms` | Public API lists (`render(..., overlay=..., align_atoms=...)` and `load(..., ensemble=True, align_atoms=...)`) and selector strings both use 1-based labels. Only the low-level `overlay.align()` helper takes 0-based lists. |
| Missing dynamic anchors | Omit annotations with absent IDs; clear missing vector host hints while retaining fixed arrows. Manual/map bond endpoints must exist in every frame. Variable-count frame rows are not inferred persistent atom identities. |

## Extending the flow

- Add common fixed features to `_finish_scene`; bind primary-source requests
  before display composition. Keep necessary dynamic frame science before the
  shared appearance/drawing boundary.
- Choose and document an option's index domain at admission. Reuse the existing
  scalar map or set selector according to its cardinality; pass bound values onward.
- Rebase source geometry only for physical changes. Transport known rigid poses
  through cells, volumes and companions together.
- Keep terminal consumers free of admission policy and core modules free of API
  back-imports. Preserve raw adapter limits explicitly instead of adding another
  request facade, phase hierarchy or universal index map.
