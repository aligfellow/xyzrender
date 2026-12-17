"""Command-line interface for xyzrender."""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _basename(input_path: str | None, from_stdin: bool) -> str:
    """Derive output basename from input file or fallback for stdin."""
    if from_stdin or not input_path:
        return "graphic"
    return Path(input_path).stem


def _parse_pairs(s: str, *, one_indexed: bool = False) -> list[tuple[int, int]]:
    """Parse pairs, retaining public numbering when requested.

    The default converts to the preset/overlay-local zero-based convention.
    """
    if not s.strip():
        return []
    pairs = []
    for part in s.split(","):
        segment = part.strip()
        if not segment:
            continue
        tokens = segment.split("-")
        if len(tokens) != 2:
            raise ValueError(f"Invalid pair {segment!r}: expected exactly one '-' per segment (e.g. 1-6,3-4)")
        try:
            a, b = int(tokens[0].strip()), int(tokens[1].strip())
        except ValueError as e:
            raise ValueError(f"Invalid pair {segment!r}: atom indices must be integers (e.g. 1-6,3-4)") from e
        pairs.append((a, b) if one_indexed else (a - 1, b - 1))
    return pairs


def _parse_gif_bounce(s: str) -> tuple[float, str | None]:
    """Parse '--gif-bounce DEG' or '--gif-bounce DEG,AXIS' → (degrees, axis-or-None)."""
    deg_str, _, axis = s.partition(",")
    try:
        degrees = float(deg_str)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"--gif-bounce: invalid degrees {deg_str!r} (expected a number)") from e
    return degrees, (axis or None)


def _flatten_specs(items: list[str]) -> list[str]:
    """Split each item on commas and flatten: ['M-L,sbm', '1-3'] → ['M-L', 'sbm', '1-3']."""
    out: list[str] = []
    for item in items:
        for part in item.split(","):
            stripped = part.strip()
            if stripped:
                out.append(stripped)
    return out


_COMPACT_HELP = """\
Usage: xyzrender [input] [options]

Input/Output:
  input                   .xyz .mol .sdf .mol2 .pdb .cif .mmcif .cube/.cub .com .nw ...
  -o FILE                 Output file (.svg, .png, .pdf, .tif, .tiff)
  -c N / -m N             Charge / multiplicity (for bond order detection)
  --smi SMILES            Render from SMILES string (requires rdkit)

Styling:
  --config NAME           Preset: default flat paton skeletal bubble btube tube
                          mtube wire graph pmol cartoon vdw overlay (or .json)
  -a F / -b F             Atom scale / Bond width
  -B COLOR / -t           Background colour / transparent
  --grad / --no-grad      Atom gradients on/off
  --gradient MODE        Atom shading: smooth or bands
  --gradient-bands N     Number of bands (default: 3)
  --fog / --no-fog        Depth fog on/off
  --dof                   Depth of field - blur "back" atoms (not bonds)
  --glow ATOMS            Add blurred glow under selected atoms
  --glow-strength F       Glow blur strength (default: 5.0)

Display:
  --hy [ATOMS] / --no-hy  Show/hide H atoms (all or specific indices)
  --only / --exclude      Keep or remove selected atoms before rendering
  --hide-metals           Drop metals after hull detection (polyhedra stay)
  --bo / --no-bo          Show/hide bond orders
  --unbond SPEC           Hide bonds: M-L  sbm  Fe-het  1-3  pi  all
  --bond PAIR             Force-show bonds: 1-3  4-5
  --haptic                Pi-coordination → single centroid bond
  --vdw [ATOMS]           VdW spheres (all or specific atoms/elements: 1,2,6-8,M,H)
  --no-bonds              Hide all bonds
  --atom-opacity A V      Per-atom fill opacity (repeatable; bond-agnostic)

Orientation:
  --orient / --no-orient  PCA auto-orientation on/off
  --rot SPEC              Camera rotation after orient (e.g. x:-30 or x:-30,y:20)
  -I                      Interactive viewer (see --viewer; default backend: vmol)
  --ref [FILE]            Save/load orientation reference

TS / NCI:
  --ts / --nci [TYPES]    Auto-detect TS bonds / NCI interactions (all or selected types)
  --ts-bond / --nci-bond  Manual bond pairs (1-indexed)

GIF Animation:
  --gif-rot [AXIS]        Rotation GIF (x/y/z/xy/xz/.../hkl, default: y)
  --gif-trj               Trajectory - requires mutiframe .xyz or calculation output
  --gif-ts                TS vibration GIF - required vib trj or output with Hessian
  --gif-vib MODE          Vibrational frequencies normal-mode GIF (zero-based mode index)
  --vib-label             Display the calculated vibrational frequency on the GIF
  --gif-diffuse           Diffuse assembly GIF
  --gif-bounce DEG[,AXIS] Bounce GIF: 0° -> +DEG -> 0° -> -DEG -> 0° (axis default: y)
  -go FILE / --gif-fps N  GIF output path / frames per second

Surfaces:
  --cube [CUBE]           Generic scalar .cube isosurface (loaded .cube or external file)
  --cube-map CUBE         Map a second scalar .cube property onto a --cube surface
  --cube-color C [NEG]    Discrete cube colour(s) for --cube/--dens/--mo/--nci-surf
  --mo / --dens           MO lobes / density isosurface shortcuts (.cube/.cub input)
  --esp CUBE              ESP colour mapping shortcut (density + ESP cubes)
  --nci-surf CUBE         Interaction gradient/dg cube (uses input .cube or --cube DENS)
  --iso F                 Isovalue — MO: 0.05, dens: 0.001; tune per cube for interaction surfaces:
                          NCIPLOT RDG: 0.3, IGMH δg_inter: 0.005, IGMH δg_intra: 0.05-0.3
  --surf [ATOMS]          Smooth external molecular surface (all / protein / ligand / resname / indices)
  --void [ATOMS]          3D enclosed internal void volume (all / protein / host atoms)
  --hull [INDICES]        Convex hull (all / "rings" / "metals" / atom subsets)
  --opacity F             Surface / overlay / ensemble opacity 0..1 (also --surf-opacity, --void-opacity)
  --surface-style STYLE   banded (default), smooth, flat, creased, schematic, mesh, contour, dot
  --surface-bands N       Shading band count or legacy ring count (>= 2)
  --surface-gradient-strength F
                          Surface shading contrast strength (0 = flat, default: 1.25)
  --surface-outline-width [PX]
                          Optional outline width across MO/dens/ESP/surf/void/pores/NCI

Overlay / Ensemble:
  --overlay FILE          Overlay molecule, protein, or docked poses (repeatable; multi-pose SDF/XYZ on proteins)
  --overlay-color COLOR   Overlay colour(s), palette, or protein mode (comma-separated for multiple overlays)
  --opacity F             Overlay / ensemble transparency 0..1
  --align / --no-align    Force / skip Kabsch/MCS alignment (default: on)
  --ensemble              Multi-frame overlay from trajectory
  --ensemble-color VALUE  Palette name, single colour, comma list, or 'cpk' (default: spectral)

Annotations:
  --idx [FMT]             Atom index labels: sn (C1), s (C), n (1)
  -l TOKENS               Annotation: "-l 1 2 d" (distance), "-l 2 a" (angles)
  --stereo [CLASSES]      Stereochemistry labels

Highlight / Regions:
  --mol-color COLOR       Flat colour for all atoms
  --hl ATOMS [COLOR]      Highlight atom group (repeatable)
  --region ATOMS CONFIG   Per-atom style region
  --radius-scale ATOMS FACTOR
                          Per-atom radius scale (multiplies on top of -a)

Protein (PDB / mmCIF):
  --protein-style STYLE   Backbone style: cartoon (default), cylinders, tube
  --protein-color MODE    auto (ss/chain), ss, chain, rainbow, plddt, palette, or color(s)
  --protein-opacity F     Ribbon opacity 0..1 (auto 0.65 under --focus)
  --protein-outline-width [PX]
                          Ribbon outline px (default: 1.5; 0 = off)
  --protein-outline-color COLOR
                          Ribbon outline color (default: darkslategray)
  --focus [LIGAND]        Orient & zoom on ligand/active site (e.g. --focus 6IC)
  --pocket [Å]            Show pocket side chains within cutoff (default: 4.0 Å)
  --pocket-labels         Haloed residue callout labels on pocket side chains
  --sidechains SPEC       Explicit side chains (e.g. A:12,ASP128,10-15)
  --sidechain-blend / --no-sidechain-blend
                          Softly mute side-chain heteroatoms 50% toward ribbon colour (default: on)
  --ligand-color COLOR    Tint ligand carbons (keeps O/N/S/hal CPK; --hl ligand for all atoms)
  --no-protein            Parse PDB/mmCIF as atomistic small molecule

Crystal:
  --cell                  Draw unit cell box
  --ghosts / --no-ghosts  Periodic image atoms on/off
  --axes / --no-axes      Crystallographic axis arrows
  --axis HKL              Orient along Miller index (e.g. 111)
  --supercell M N L       Repeat unit cell

Run 'xyzrender --help' for full details on every option.
"""


def _build_parser(version: str) -> argparse.ArgumentParser:
    """Construct the ``xyzrender`` CLI argument parser."""
    from xyzrender.config import preset_names

    preset_list = ", ".join(preset_names())
    p = argparse.ArgumentParser(prog="xyzrender", description="Publication-quality molecular graphics.")
    p.add_argument("-v", "--version", action="version", version=f"%(prog)s {version}")

    # --- Input / Output ---
    io_g = p.add_argument_group("input/output")
    io_g.add_argument(
        "input",
        nargs="?",
        help="Input file (.xyz, .mol, .sdf, .mol2, .pdb, .smi, .cif, .mmcif, .cube/.cub, "
        ".com, .gjf, .inp, .nw, .vasp, POSCAR, .in, …)",
    )
    io_g.add_argument("-o", "--output", help="Output file (.svg, .png, .pdf, .tif, .tiff)")
    io_g.add_argument("-c", "--charge", type=int, default=0)
    io_g.add_argument("-m", "--multiplicity", type=int, default=None)
    io_g.add_argument("--bohr", action="store_true", default=False, help="Input coordinates are in Bohr")
    io_g.add_argument("-d", "--debug", action="store_true", help="Debug output")
    io_g.add_argument(
        "--smi",
        default=None,
        metavar="SMILES",
        help="Parse a SMILES string directly (requires rdkit: pip install 'xyzrender[smi]')",
    )
    io_g.add_argument(
        "--mol-frame",
        type=int,
        default=0,
        metavar="N",
        help="Record index to read from a multi-molecule SDF file (default: 0)",
    )
    io_g.add_argument(
        "--rebuild",
        action="store_true",
        default=False,
        help="Ignore file connectivity and re-detect bonds with xyzgraph",
    )

    # --- Styling ---
    style_g = p.add_argument_group("styling")
    style_g.add_argument(
        "--config",
        default=None,
        help=f"Config preset or JSON path ({preset_list})",
    )
    style_g.add_argument("-S", "--canvas-size", type=int, default=None)
    style_g.add_argument("-a", "--atom-scale", type=float, default=None)
    style_g.add_argument(
        "--radius-scale",
        nargs=2,
        action="append",
        default=None,
        metavar=("ATOMS", "FACTOR"),
        help='Scale atom radii: --radius-scale "1,2-4,M" 2.0. Repeatable. Multiplies on top of -a.',
    )
    style_g.add_argument(
        "--atom-opacity",
        nargs=2,
        action="append",
        default=None,
        metavar=("ATOMS", "VALUE"),
        help=(
            'Per-atom fill opacity: --atom-opacity "1-5" 0.3. Repeatable. '
            "Affects the atom circle only; adjacent bonds stay fully opaque."
        ),
    )
    style_g.add_argument("-b", "--bond-width", type=float, default=None)
    style_g.add_argument("-s", "--atom-stroke-width", type=float, default=None)
    style_g.add_argument("--bond-color", default=None, help="Bond color (hex or named)")
    style_g.add_argument("--bond-outline-color", default=None, help="Bond outline color (hex or named)")
    style_g.add_argument("--bond-outline-width", type=float, default=None, help="Bond outline width in px (0 = off)")
    style_g.add_argument("-B", "--background", default=None)
    style_g.add_argument("-t", "--transparent", action="store_true", default=None, help="Transparent background")
    style_g.add_argument("-Hls", "--hue-shift-factor", type=float, default=None, help="Hue gradient contrast")
    style_g.add_argument("-hLs", "--light-shift-factor", type=float, default=None, help="Lightness gradient contrast")
    style_g.add_argument(
        "-hlS", "--saturation-shift-factor", type=float, default=None, help="Saturation gradient contrast"
    )
    style_g.add_argument("--grad", action=argparse.BooleanOptionalAction, default=None, help="Radial gradients")
    style_g.add_argument("--gradient", dest="grad", choices=("smooth", "bands"), help="Atom shading mode")
    style_g.add_argument("--gradient-bands", type=int, default=None, metavar="N", help="Number of shading bands")
    style_g.add_argument("-F", "--fog-strength", type=float, default=None, help="Fog strength")
    style_g.add_argument("--fog-color", default=None, help="Fog tint (default: derived from the background)")
    style_g.add_argument("--vdw-opacity", type=float, default=None, help="VdW sphere opacity")
    style_g.add_argument("--vdw-scale", type=float, default=None, help="VdW sphere radius scale")
    style_g.add_argument("--atom-gradient-strength", type=float, default=None, help="Atom gradient strength")
    style_g.add_argument("--bond-gradient-strength", type=float, default=None, help="Bond gradient strength")
    style_g.add_argument("--vdw-gradient-strength", type=float, default=None, help="VdW sphere gradient strength")
    style_g.add_argument(
        "--vdw-interlocking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Draw the --vdw overlay as interlocked silhouettes (default: on)",
    )
    style_g.add_argument(
        "--atom-interlocking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Draw primary atom spheres as interlocked silhouettes (default: off; on in --config vdw)",
    )
    style_g.add_argument(
        "--vdw-outline-width", type=float, default=None, help="VdW overlay outline width (0 = no outline)"
    )
    style_g.add_argument("--vdw-outline-color", type=str, default=None, help="VdW overlay outline colour")
    style_g.add_argument("--h-scale", type=float, default=None, help="H atom radius scale (primary atoms)")
    style_g.add_argument("--vdw-h-scale", type=float, default=None, help="H atom radius scale on the --vdw overlay")

    # --- Display ---
    disp_g = p.add_argument_group("display")
    disp_g.add_argument(
        "--hy",
        nargs="?",
        const="",
        default=None,
        metavar="ATOMS",
        help='Show H atoms (no args=all, or indices like "1-5,8")',
    )
    disp_g.add_argument(
        "--no-hy",
        action="store_true",
        default=False,
        help="Hide C-bound H except those on R/S stereocenters or explicit TS/NCI bonds",
    )
    disp_g.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="ATOMS",
        help=(
            'Render only selected atoms: --only "1-24" or --only "C,N,O". Repeatable. '
            "Cube/surface fields (--mo, --dens, --esp, --nci) are not cropped to the filter."
        ),
    )
    disp_g.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="ATOMS",
        help=(
            'Exclude selected atoms from the render: --exclude "25-40" or --exclude "Na,Cl". Repeatable. '
            "Cube/surface fields (--mo, --dens, --esp, --nci) are not cropped to the filter."
        ),
    )
    disp_g.add_argument(
        "--hide-metals",
        action="store_true",
        default=False,
        help=(
            "Remove metal atoms after hull/pore detection so --hull metals still builds "
            "coordination polyhedra, then omits the metals from the figure"
        ),
    )
    disp_g.add_argument(
        "--no-bonds", action="store_true", default=None, help="Hide all bonds (e.g. space-filling style)"
    )
    disp_g.add_argument(
        "--unbond",
        nargs="+",
        default=[],
        metavar="SPEC",
        help=(
            'Hide bonds by rule or index pair: "M-L sbm Fe-het 1-3" (comma or space separated). '
            '"all" or "*" hides every covalent bond.'
        ),
    )
    disp_g.add_argument(
        "--bond",
        nargs="+",
        default=[],
        metavar="PAIR",
        help='Force-show/add bonds: "1-3 4-5" (1-indexed, overrides --unbond)',
    )
    disp_g.add_argument("--bo", action=argparse.BooleanOptionalAction, default=None, help="Bond orders")
    disp_g.add_argument(
        "--haptic",
        action="store_true",
        default=None,
        help="Replace pi-coordination bonds with single metal-to-centroid bond",
    )
    disp_g.add_argument(
        "-k", "--kekule", action="store_true", default=False, help="Use Kekule bond orders (no aromatic 1.5)"
    )
    disp_g.add_argument("--fog", action=argparse.BooleanOptionalAction, default=None, help="Depth fog")
    disp_g.add_argument(
        "--skeletal-label-color", default=None, help="Override all element label colors in skeletal mode (hex or named)"
    )
    disp_g.add_argument(
        "--vdw",
        nargs="?",
        const="",
        default=None,
        help='VdW spheres (no args=all, or selectors like "1-20,25", "M", "Pt")',
    )

    # --- Surfaces (generic cube / cube-map base + MO / density / ESP / NCI shortcuts) ---
    surf_g = p.add_argument_group("surfaces")
    surf_g.add_argument(
        "--cube",
        nargs="?",
        const=True,
        default=None,
        metavar="CUBE",
        help="Render generic scalar .cube isosurface (bare flag uses input .cube, or pass an external CUBE path)",
    )
    surf_g.add_argument(
        "--cube-map",
        default=None,
        metavar="CUBE",
        dest="cube_map",
        help="Map a second scalar .cube property onto a --cube isosurface (implies --cube)",
    )
    surf_g.add_argument(
        "--cube-color",
        nargs="+",
        default=None,
        metavar="COLOR",
        dest="cube_color",
        help="Discrete color(s) for --cube/--dens/--mo/--nci-surf: 1 color (single-sign) or 2 colors (bipolar ±iso)",
    )
    surf_g.add_argument("--mo", action="store_true", default=False, help="Render MO lobes from .cube/.cub input")
    surf_g.add_argument(
        "--dens", action="store_true", default=False, help="Render density isosurface from .cube/.cub input"
    )
    surf_g.add_argument(
        "--esp", default=None, metavar="CUBE", help="ESP cube file for potential coloring (implies --dens)"
    )
    surf_g.add_argument(
        "--nci-surf",
        default=None,
        metavar="CUBE",
        dest="nci_surf",
        help="Interaction gradient/dg cube (uses input density .cube, or pair with --cube DENS for PDB/CIF/XYZ)",
    )
    surf_g.add_argument(
        "--nci-mode",
        default=None,
        help=(
            "NCI surface coloring: mapped (default, per-point sign(lambda2)*rho), "
            "avg (per-patch mean), uniform, or a colour name/hex"
        ),
    )
    surf_g.add_argument(
        "--iso",
        type=float,
        default=None,
        help=(
            "Isosurface threshold. "
            "MO default: 0.05, density/ESP default: 0.001. "
            "For interaction surfaces, defaults are starting points and should be tuned per cube: "
            "NCI low-field (NCIPLOT RDG): 0.3; "
            "NCI high-field (Multiwfn IGMH δg_inter): 0.005, IGMH δg_intra typically 0.05-0.3"
        ),
    )
    surf_g.add_argument(
        "--opacity",
        type=float,
        default=None,
        help="Surface / overlay / ensemble opacity (0-1; default: 0.7 cubes/void, 0.9 NCI)",
    )
    surf_g.add_argument(
        "--surface-style",
        default=None,
        metavar="STYLE",
        dest="surface_style",
        help=(
            "Surface style: banded (default), smooth, flat, creased (flat + ink depth creases), "
            "schematic, mesh, contour, dot"
        ),
    )
    surf_g.add_argument(
        "--surface-bands",
        type=int,
        default=None,
        dest="surface_bands",
        help="Number of shading bands (banded/smooth) or contour rings (stylised dens/ESP); must be >= 2",
    )
    surf_g.add_argument(
        "--surface-gradient-strength",
        type=float,
        default=None,
        dest="surface_gradient_strength",
        help="Shading contrast strength for surfaces (default: 1.25; 0 = flat, higher = deeper contrast)",
    )
    surf_g.add_argument(
        "--surface-outline-width",
        type=float,
        nargs="?",
        const=2.0,
        default=None,
        dest="surface_outline_width",
        help="Outline width in px across MO, density, ESP, surf, void, pores, and NCI (bare flag = 2.0; 0 = off)",
    )
    surf_g.add_argument(
        "--surface-outline-color",
        default=None,
        dest="surface_outline_color",
        help="Surface outline color (hex or named; default: black)",
    )
    surf_g.add_argument(
        "--surf",
        nargs="?",
        const="",
        default=None,
        metavar="ATOMS",
        help=(
            "Smooth external molecular surface (bare = all atoms on molecules, polymer on proteins; "
            "or selector e.g. '1-138', 'protein', 'ligand', '6IC', 'all', 'protein,ligand')"
        ),
    )
    surf_g.add_argument(
        "--surf-color",
        default=None,
        help=(
            "External surface color: hex/named (default: steelblue for molecules, lightgray for proteins), "
            "or 'hydrophobicity' on proteins"
        ),
    )
    surf_g.add_argument(
        "--surf-probe", type=float, default=None, help="External surface probe radius in Å (default: 1.4)"
    )
    surf_g.add_argument(
        "--surf-layer",
        choices=["front", "back"],
        default=None,
        help="External surface depth layer: front (default for molecules) or back (default for proteins)",
    )
    surf_g.add_argument(
        "--surf-opacity",
        type=float,
        default=None,
        help=(
            "External molecular surface opacity 0-1 "
            "(default: 0.70 for molecules, 0.35 for proteins; decouples --surf from cube/void opacity)"
        ),
    )
    surf_g.add_argument(
        "--void",
        nargs="?",
        const="",
        default=None,
        metavar="ATOMS",
        help="3D rolling-ball enclosed internal void surface (bare = all/protein, or selector e.g. '1-138', 'protein')",
    )
    surf_g.add_argument("--void-color", default=None, help="Internal void surface color (hex or named; default: peru)")
    surf_g.add_argument(
        "--void-probe",
        type=float,
        default=None,
        help="Inner rolling-ball probe radius in Å for --void (default: auto)",
    )
    surf_g.add_argument(
        "--void-opacity",
        type=float,
        default=None,
        help="Internal void surface opacity (0-1; decouples --void from --surf / cube opacity)",
    )
    surf_g.add_argument(
        "--hull",
        nargs="*",
        default=None,
        metavar="INDICES",
        help='Convex hull (no args = all heavy atoms; "rings" = per aromatic ring;'
        ' "metals" = coordination polyhedra around metal centres;'
        ' "faces" = 2D structural faces colored by size (sheets);'
        ' "pores" = 3D pore windows via coarse-grained net topology (MOFs);'
        ' or 1-indexed subsets e.g. "1-6" or "1-6 7-12")',
    )
    surf_g.add_argument(
        "--hull-color", nargs="+", default=None, help="Hull fill color(s) (hex or named, one per subset)"
    )
    surf_g.add_argument("--hull-opacity", type=float, default=None, help="Hull fill opacity (0-1)")
    surf_g.add_argument(
        "--hull-color-type",
        choices=["type", "size", "env"],
        default="type",
        help="Ring colouring: 'type' = atom types + size, 'size' = size only, 'env' = type + ring fusion",
    )
    surf_g.add_argument(
        "--hull-edge",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Draw/hide non-bond hull edges (default: on)",
    )
    surf_g.add_argument(
        "--hull-edge-width-ratio",
        type=float,
        default=None,
        help="Hull edge stroke width as fraction of bond width (default: 0.5)",
    )
    surf_g.add_argument(
        "--ring-max-size",
        type=int,
        default=100,
        dest="ring_max_size",
        help="Max ring size for --hull faces/pore detection (default: 100)",
    )
    surf_g.add_argument(
        "--ring-min-size",
        type=int,
        default=3,
        dest="ring_min_size",
        help="Min ring size for --hull faces/pore detection (default: 3)",
    )
    surf_g.add_argument(
        "--face-planarity",
        type=float,
        default=0.25,
        help="Planarity tolerance for 3D face detection (0=strict, 1=permissive, default: 0.25)",
    )
    surf_g.add_argument(
        "--pore",
        action="store_true",
        default=False,
        help="Detect pore cavities and draw inscribed sphere(s)",
    )
    surf_g.add_argument("--pore-color", default=None, help="Pore sphere color (default: darkgoldenrod)")
    surf_g.add_argument("--pore-opacity", type=float, default=None, help="Pore sphere opacity (default: 0.5)")

    # --- Protein rendering (PDB / mmCIF) ---
    prot_g = p.add_argument_group("Protein rendering (PDB / mmCIF)")
    prot_g.add_argument(
        "--protein",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force or disable protein ribbon parsing for PDB/mmCIF inputs (default: auto-detect >=12 AA residues)",
    )
    prot_g.add_argument(
        "--protein-style",
        choices=["cartoon", "cylinders", "tube"],
        default=None,
        help="Protein backbone style: cartoon (default), cylinders, or tube",
    )
    prot_g.add_argument(
        "--protein-color",
        default=None,
        help=(
            "Protein colouring: auto (default: ss for 1 chain, chain for >=2), "
            "ss, chain, rainbow, plddt, bfactor, a continuous palette (viridis, batlow, roma, vik, …), "
            "a color name/hex, or comma-separated chain colors"
        ),
    )
    prot_g.add_argument(
        "--protein-opacity",
        type=float,
        default=None,
        help="Protein ribbon opacity 0-1 (default: 1.0 full, auto 0.65 under --focus)",
    )
    from xyzrender.types import DEFAULT_PROTEIN_OUTLINE_WIDTH

    prot_g.add_argument(
        "--protein-outline-width",
        type=float,
        nargs="?",
        const=DEFAULT_PROTEIN_OUTLINE_WIDTH,
        default=None,
        dest="protein_outline_width",
        help="Protein ribbon outline width in px (default: 1.5; bare = 1.5, 0 = off)",
    )
    prot_g.add_argument(
        "--protein-outline-color",
        default=None,
        dest="protein_outline_color",
        help="Protein ribbon outline color (hex or named; default: darkslategray)",
    )
    prot_g.add_argument(
        "--focus",
        nargs="?",
        const="ligand",
        default=None,
        metavar="LIGAND",
        help="PCA-orient on ligand, crop viewport, and centre GIF rotation (bare = all ligands, or resname e.g. '6IC')",
    )
    prot_g.add_argument(
        "--pocket",
        nargs="?",
        const="4.0",
        default=None,
        metavar="ANGSTROM",
        help="Show binding-pocket side chains within cutoff (default: 4.0 Å; add --nci for dashed contacts)",
    )
    prot_g.add_argument(
        "--sidechains",
        default=None,
        metavar="SPEC",
        help="Explicit protein side chains to draw atomistically (e.g. 'A:12,A:16,ASP128,A:52A')",
    )
    prot_g.add_argument(
        "--ligand-color",
        default=None,
        help=(
            "Tint ligand carbons only while keeping O/N/S/P/halogens in CPK "
            "(scoped to focused ligand under --focus; use --hl ligand COLOR for all-atom highlight)"
        ),
    )
    prot_g.add_argument(
        "--pocket-labels",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Show/hide haloed residue labels on interacting pocket / explicit side chains (default: off)",
    )
    prot_g.add_argument(
        "--sidechain-blend",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Softly mute pocket/explicit side-chain heteroatoms 50%% toward their ribbon colour (default: on)",
    )

    # --- Overlay / ensemble ---
    ov_g = p.add_argument_group("overlay / ensemble")
    ov_g.add_argument(
        "--overlay",
        action="append",
        default=None,
        metavar="FILE",
        help=(
            "Overlay molecule, protein, or docked ligand poses (repeatable; "
            "multi-record SDF/XYZ files auto-expand on proteins and preserve receptor coordinates)"
        ),
    )
    ov_g.add_argument(
        "--overlay-color",
        default=None,
        dest="overlay_color",
        help=(
            "Overlay color (hex/named, default: mediumorchid; comma-separated for multiple overlays; "
            "proteins also accept plddt, ss, chain, rainbow, a continuous palette, or chain colors)"
        ),
    )
    ov_g.add_argument(
        "--ensemble",
        action="store_true",
        default=False,
        help="Ensemble overlay for multi-frame XYZ trajectories (align all frames onto the first)",
    )
    ov_g.add_argument(
        "--align-atoms",
        default=None,
        dest="align_atoms",
        help=(
            "Alignment subset (min 3 atoms).  Numeric: 1-indexed IDs "
            '("1,2,3" or "1-6").  Symbolic: element/category tokens '
            '("M,L" picks the metal + its first coordination shell; '
            '"Fe,P" picks Fe atoms and any P atoms bonded to them).'
        ),
    )
    ov_g.add_argument(
        "--align",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="align",
        help=(
            "Kabsch/MCS alignment toggle for --overlay and --ensemble (default: on). "
            "Use --no-align to skip alignment and keep each structure's raw coordinates; "
            "--align forces it on even when a preset set auto_align=false."
        ),
    )
    ov_g.add_argument(
        "--overlay-unbond",
        nargs="+",
        default=[],
        dest="overlay_unbond",
        metavar="SPEC",
        help="Hide bonds on the overlay molecule only (same syntax as --unbond).",
    )
    ov_g.add_argument(
        "--overlay-bond",
        nargs="+",
        default=[],
        dest="overlay_bond",
        metavar="PAIR",
        help="Force-show / add bonds on the overlay molecule only (1-indexed pairs, overlay-local).",
    )
    ov_g.add_argument(
        "--overlay-show",
        nargs="+",
        default=[],
        dest="overlay_show",
        metavar="SPEC",
        help=(
            "Render only these atoms of the overlay (same selector grammar as --hl: "
            'ranges, element symbols, "M", "het", "all"). Applied after alignment '
            "so the Kabsch/MCS fit still uses the whole scaffold."
        ),
    )
    ov_g.add_argument(
        "--overlay-atom-scale",
        type=float,
        default=None,
        dest="overlay_atom_scale",
        help="Absolute atom scale for the overlay only (mirrors --atom-scale; independent of primary).",
    )
    ov_g.add_argument(
        "--overlay-bond-width",
        type=float,
        default=None,
        dest="overlay_bond_width",
        help="Bond width for the overlay only (mirrors --bond-width; independent of primary).",
    )
    ov_g.add_argument(
        "--overlay-ts",
        action="store_true",
        default=False,
        dest="overlay_ts",
        help="Run graphRC TS detection on the overlay (mirrors --ts)",
    )
    ov_g.add_argument(
        "--overlay-ts-bond",
        default=None,
        dest="overlay_ts_bond",
        help='Manual TS bond pair(s) on the overlay, 1-indexed in the overlay\'s atom list: "1-6,3-4"',
    )
    # Fine-tune overlay styling (atom_stroke_*, bond_color, bond_outline_*) lives
    # in preset JSON / OverlayConfig only — kept off the CLI to avoid flag bloat.
    ov_g.add_argument(
        "--ensemble-color",
        default=None,
        dest="ensemble_color",
        help="Palette name (viridis, plasma, spectral, coolwarm, RdBu, rainbow, batlow, roma, vik, bam, managua), "
        "a single color, comma-separated colors, or 'cpk' for per-element atom colours "
        "(default: spectral)",
    )
    # --- Orientation ---
    orient_g = p.add_argument_group("orientation")
    orient_g.add_argument(
        "--orient", action=argparse.BooleanOptionalAction, default=None, help="Auto-orientation (default: on)"
    )
    orient_g.add_argument(
        "--rot",
        action="append",
        default=None,
        metavar="SPEC",
        help=(
            "Post-orientation camera rotation(s) in degrees, e.g. --rot x:-30 or --rot x:-30,y:20 "
            "(repeatable; overrides --mo default x:-30 tilt)"
        ),
    )
    orient_g.add_argument(
        "-I", "--interactive", action="store_true", help="Open in interactive viewer for rotation (see --viewer)"
    )
    orient_g.add_argument(
        "--viewer",
        choices=["vmol", "ase"],
        default="vmol",
        help="Viewer backend for -I: 'vmol' (default, requires vmol) or 'ase' (requires ase)",
    )
    orient_g.add_argument(
        "--ref",
        nargs="?",
        const="reference.xyz",
        default=None,
        metavar="FILE",
        help="Save/load orientation reference for consistent rendering",
    )

    # --- TS / NCI ---
    ts_g = p.add_argument_group("transition state / NCI")
    ts_g.add_argument("--ts", action="store_true", dest="ts_detect", help="Auto-detect TS bonds via graphRC")
    ts_g.add_argument("--ts-frame", type=int, default=0, help="TS reference frame for graphRC (0-indexed)")
    ts_g.add_argument("--ts-bond", default=None, help='Manual TS bond pair(s), 1-indexed: "1-6,3-4"')
    ts_g.add_argument(
        "--ts-color", default=None, help="Flat colour for TS dashes (hex or named); overrides --ts-element"
    )
    ts_g.add_argument(
        "--ts-element",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Atom-coloured halves on TS dashes (default off; needs a by_element preset)",
    )
    ts_g.add_argument(
        "--ts-dash",
        default=None,
        metavar="LEN,GAP",
        help="TS dash length,gap as bond_width multiples (default 1.2,2.2)",
    )
    ts_g.add_argument(
        "--ts-width",
        type=float,
        default=None,
        metavar="MULT",
        help="TS line width as a bond_width multiple (default 1.2)",
    )
    ts_g.add_argument(
        "--nci",
        nargs="?",
        const=True,
        default=False,
        metavar="TYPES",
        dest="nci_detect",
        help="Auto-detect NCIs via xyzgraph; optionally select comma-separated exact types or hb/pi/ion groups",
    )
    ts_g.add_argument("--nci-bond", default=None, help='Manual NCI bond pair(s), 1-indexed: "1-5,2-8"')
    ts_g.add_argument(
        "--nci-color", default=None, help="Flat colour for NCI/haptic dots (hex or named); overrides --nci-element"
    )
    ts_g.add_argument(
        "--nci-element",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Atom-coloured halves on NCI/haptic dots (default off; on in pmol/btube/tube/mtube)",
    )
    ts_g.add_argument(
        "--nci-dash",
        default=None,
        metavar="LEN,GAP",
        help="NCI/haptic dot length,gap as bond_width multiples (default 0.08,2.0)",
    )
    ts_g.add_argument(
        "--nci-width",
        type=float,
        default=None,
        metavar="MULT",
        help="NCI/haptic line width as a bond_width multiple (default 1.0)",
    )

    # --- GIF animation ---
    gif_g = p.add_argument_group("GIF animation")
    gif_g.add_argument("--gif-ts", action="store_true", help="TS vibration GIF (via graphRC)")
    gif_g.add_argument(
        "--gif-vib",
        type=int,
        default=None,
        metavar="MODE",
        help="Vibrational frequency normal-mode GIF (zero-based mode index)",
    )
    gif_g.add_argument("--gif-trj", action="store_true", help="Trajectory/optimization GIF (multi-frame input)")
    gif_g.add_argument(
        "--trj-bonds",
        action="store_true",
        help="Re-detect bonds for every frame (use for NEB-TS MEPs where connectivity changes)",
    )
    gif_g.add_argument(
        "--var-atoms",
        action="store_true",
        help="Allow --gif-trj frames with differing atom counts instead of rejecting them",
    )
    gif_g.add_argument(
        "--gif-rot",
        nargs="?",
        const="y",
        default=None,
        help="Rotation GIF (default axis: y). Combinable with --gif-ts/--gif-vib.",
    )
    gif_g.add_argument("--gif-diffuse", action="store_true", help="Diffuse/assembly GIF — atoms scatter and reassemble")
    gif_g.add_argument("-go", "--gif-output", default=None, help="GIF output path")
    gif_g.add_argument("--gif-fps", type=int, default=10, help="GIF frames per second (default: 10)")
    gif_g.add_argument("--rot-frames", type=int, default=120, help="Rotation frames (default: 120)")
    gif_g.add_argument(
        "--vib-frames",
        type=int,
        default=None,
        help="Number of frames for --gif-ts/--gif-vib (default: 20; positive multiple of 4)",
    )
    gif_g.add_argument(
        "--vib-scale",
        type=float,
        default=1.0,
        metavar="SCALE",
        help="Vibrational displacement scale (default: 1.0)",
    )
    gif_g.add_argument(
        "--vib-label",
        action="store_true",
        help="Display the calculated vibrational frequency on the GIF",
    )
    gif_g.add_argument(
        "--gif-bounce",
        type=_parse_gif_bounce,
        default=None,
        metavar="DEG[,AXIS]",
        help="Bounce rotation: amplitude in degrees, optionally with axis (e.g. 50 or 50,xy). Default axis: y.",
    )
    gif_g.add_argument("--diffuse-frames", type=int, default=60, help="Number of diffuse frames (default: 60)")
    gif_g.add_argument("--diffuse-noise", type=float, default=0.3, help="Per-frame random walk noise (default: 0.3)")
    gif_g.add_argument(
        "--diffuse-bonds",
        choices=["fade", "show", "hide"],
        default="fade",
        help="Bond visibility during diffuse: fade (default), show, or hide",
    )
    gif_g.add_argument(
        "--diffuse-rot",
        type=int,
        nargs="?",
        const=180,
        default=None,
        metavar="DEG",
        help="Add rotation during diffuse (default: 180°)",
    )
    gif_g.add_argument(
        "--diffuse-forward", action="store_true", help="Play forward (molecule → noise) instead of assembly"
    )
    gif_g.add_argument(
        "--anchor",
        default=None,
        metavar="ATOMS",
        help='Atoms that stay fixed, e.g. "1-5,8"',
    )

    # --- Atom color / Highlight ---
    hl_g = p.add_argument_group("highlight")
    hl_g.add_argument(
        "--mol-color", default=None, metavar="COLOR", help="Flat color for all atoms and bonds (overrides CPK)"
    )
    hl_g.add_argument(
        "--hl",
        nargs="+",
        action="append",
        default=None,
        metavar=("ATOMS", "COLOR"),
        help='Highlight atom group: --hl "1-5,8" [color]. Can be repeated. Auto-colors if no color given.',
    )

    # --- Style regions ---
    region_g = p.add_argument_group("style regions")
    region_g.add_argument(
        "--region",
        nargs=2,
        action="append",
        default=None,
        metavar=("ATOMS", "CONFIG"),
        help="Render atom subset with a different style: "
        '--region "1-5" flat or --region "Pt" flat or --region "M" tube.',
    )

    # --- Bond coloring ---
    bond_color_g = p.add_argument_group("bond coloring")
    bond_color_g.add_argument(
        "--bond-by-element",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Color bonds by endpoint atom colors (on by default in tube preset)",
    )
    bond_color_g.add_argument(
        "--bond-gradient",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Cylinder shading on bonds (3D tube look). On by default in tube preset.",
    )

    # --- Depth of field ---
    dof_g = p.add_argument_group("depth of field")
    dof_g.add_argument(
        "--dof", action="store_true", default=None, help="Depth-of-field blur (does not affect bonds/lines)"
    )
    dof_g.add_argument(
        "--dof-strength", type=float, default=None, metavar="FLOAT", help="DoF max blur strength (default: 3.0)"
    )
    dof_g.add_argument(
        "--glow",
        default=None,
        metavar="ATOMS",
        help='Glow selected atoms with blur, e.g. "1-5,8", "N,O", "M", "all"',
    )
    dof_g.add_argument(
        "--glow-strength",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Glow blur strength (default: 5.0)",
    )

    # --- Measurements & annotations ---
    annot_g = p.add_argument_group("measurements & annotations")
    annot_g.add_argument(
        "--label-size", type=float, default=None, metavar="PT", help="Label font size (overrides preset)"
    )
    annot_g.add_argument(
        "--stereo",
        nargs="?",
        const="",
        default=None,
        metavar="CLASSES",
        help=(
            "Add stereochemistry labels from 3D geometry. "
            "Optional comma-separated class filter: point, ez, axis, plane, helix. "
            "Omit CLASSES to show all."
        ),
    )
    annot_g.add_argument(
        "--stereo-style",
        default="atom",
        choices=["atom", "label"],
        metavar="STYLE",
        help="R/S label placement: atom (centered) or label (offset). Default: atom.",
    )
    annot_g.add_argument(
        "--measure",
        nargs="*",
        default=None,
        metavar="TYPE",
        help="Print bond measurements to stdout: d (distances), a (angles), t (dihedrals). "
        "Combine: --measure d a. Omit types for all.",
    )
    annot_g.add_argument(
        "--idx",
        nargs="?",
        const="sn",
        default=None,
        metavar="FMT",
        help="Label all atoms with index in SVG: sn (C1, default), s (C only), n (number only)",
    )
    annot_g.add_argument(
        "-l",
        dest="label_specs",
        nargs="+",
        action="append",
        default=None,
        metavar="TOKEN",
        help=(
            "Annotate SVG (repeatable): "
            '"-l 1 2 d" (bond distance), "-l 2 a" (all angles at atom 2), '
            '"-l 1 2 3 4 t" (dihedral polyline), "-l 1 +0.5" (custom atom label), '
            '"-l 1 2 NBO" (custom bond label). Indices 1-based.'
        ),
    )
    annot_g.add_argument(
        "--label",
        default=None,
        metavar="FILE",
        help="Annotation file (same spec syntax as -l, one per line, # comments, comma or space separated)",
    )
    annot_g.add_argument(
        "--cmap",
        default=None,
        metavar="FILE",
        help="Atom property colormap file: two columns (1-indexed atom index, value); header lines are skipped",
    )
    annot_g.add_argument(
        "--bond-cmap",
        default=None,
        metavar="FILE",
        help="Bond property colormap file: three columns (1-indexed atom i, j, value); header lines are skipped",
    )
    annot_g.add_argument(
        "--cmap-range",
        nargs=2,
        type=float,
        default=None,
        metavar=("VMIN", "VMAX"),
        help="Explicit vmin/vmax for --cmap, --bond-cmap, and --esp colorbars (default: auto from data)",
    )
    annot_g.add_argument(
        "--cmap-palette",
        default=None,
        metavar="NAME",
        help="Shared scalar palette override (viridis, plasma, spectral, coolwarm, RdBu, rainbow, "
        "batlow, roma, vik, bam, managua; default: viridis for --cmap, rainbow for --esp)",
    )
    annot_g.add_argument(
        "--cbar",
        action="store_true",
        default=None,
        help="Add a vertical colorbar on the right for --cmap, --bond-cmap, or --esp data",
    )
    annot_g.add_argument(
        "--cbar-unit",
        default=None,
        metavar="TEXT",
        help="Unit label printed above the colorbar (e.g. kcal/mol)",
    )
    annot_g.add_argument(
        "--cmap-symm",
        action="store_true",
        default=None,
        help="Symmetric colormap range about zero: [-max(|v|), +max(|v|)]",
    )
    annot_g.add_argument(
        "--vector",
        default=None,
        metavar="FILE",
        help=(
            "JSON file defining vector arrows to overlay on the image.  "
            'Each entry: {"origin": "com"|<atom_index>|[x,y,z], '
            '"vector": [vx,vy,vz], "color": "#rrggbb", "label": "μ", "scale": 1.0}'
        ),
    )
    annot_g.add_argument(
        "--vector-scale",
        type=float,
        default=None,
        metavar="FACTOR",
        help="Global length scale factor applied to all vector arrows (default: 1.0)",
    )

    # --- Crystal / periodic structures ---
    crystal_g = p.add_argument_group("crystal / periodic structures")
    crystal_g.add_argument(
        "--cell",
        action="store_true",
        default=False,
        help=(
            "Draw the unit cell box from an extXYZ Lattice= header (shows cell box, "
            "axes, and periodic image atoms unless turned off with --no-axes / --no-ghosts)."
        ),
    )
    crystal_g.add_argument("--no-cell", action="store_true", default=False, help="Hide the unit cell box")
    crystal_g.add_argument(
        "--ghosts",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Show/hide periodic image atoms (default: on when --cell, off otherwise)",
    )
    crystal_g.add_argument(
        "--axes",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Show/hide crystallographic axis arrows a/b/c (default: on unless --no-cell)",
    )
    crystal_g.add_argument("--cell-color", default=None, help="Unit cell box color (hex or named, default: gray)")
    crystal_g.add_argument("--cell-width", type=float, default=None, help="Unit cell box line width (default: 10.0)")
    crystal_g.add_argument(
        "--ghost-opacity",
        type=float,
        default=None,
        help="Opacity for ghost (periodic image) atoms/bonds (default: 0.5)",
    )
    crystal_g.add_argument(
        "--axis",
        default=None,
        metavar="HKL",
        help=(
            "Orient crystal looking down a crystallographic direction, e.g. --axis 111. "
            "Each digit is one Miller index (0-9). Requires --cell."
        ),
    )
    crystal_g.add_argument(
        "--supercell",
        nargs=3,
        type=int,
        default=(1, 1, 1),
        metavar=("M", "N", "L"),
        help="Repeat the unit cell M N L times along a, b, c. Default: 1 1 1.",
    )
    crystal_g.add_argument(
        "--unwrap",
        action="store_true",
        default=False,
        help=(
            "Reassemble molecules split across periodic boundaries so each is drawn whole. "
            "Ghost atoms are disabled. Fully-connected frameworks are left unchanged."
        ),
    )

    return p


def main() -> None:
    """Entry point for the CLI."""
    from xyzrender import __version__

    # Intercept -h before argparse to print compact help
    if "-h" in sys.argv[1:] and "--help" not in sys.argv[1:]:
        print(f"xyzrender v{__version__} — publication-quality molecular graphics\n")
        print(_COMPACT_HELP)
        raise SystemExit(0)

    p = _build_parser(__version__)
    args = p.parse_args()

    # ``--nci``, ``--focus``, ``--pocket``, and ``--cube-color`` take optional/variable args,
    # so argparse may consume an input path placed after them. Preserve original option ordering.
    if args.input is None and isinstance(args.nci_detect, str) and Path(args.nci_detect).is_file():
        args.input = args.nci_detect
        args.nci_detect = True
    if args.input is None and isinstance(args.focus, str) and Path(args.focus).is_file():
        args.input = args.focus
        args.focus = "ligand"
    if args.input is None and args.cube_color and len(args.cube_color) >= 2 and Path(args.cube_color[-1]).is_file():
        args.input = args.cube_color.pop()
    if args.interactive and args.rot:
        p.error("--rot cannot be combined with -I / --interactive")
    _pocket: bool | float = False
    if args.pocket is not None:
        if args.input is None and Path(args.pocket).is_file():
            args.input = args.pocket
            _pocket = 4.0
        else:
            try:
                _pocket = float(args.pocket)
            except ValueError:
                p.error(f"argument --pocket: invalid cutoff {args.pocket!r} (expected positive Å distance)")
            if not math.isfinite(_pocket) or _pocket <= 0:
                p.error(f"argument --pocket: cutoff must be finite and > 0 Å, got {_pocket}")
    from_stdin = not args.input and not sys.stdin.isatty()
    if not args.input and not args.smi and not from_stdin:
        p.error("No input file provided. Pass a file path, --smi, or pipe via stdin.")
    if args.input and not Path(args.input).is_file():
        p.error(f"No such file or directory: {args.input!r}")
    from xyzrender import configure_logging
    from xyzrender.api import (
        _load_overlay_mols,
        _needs_ts_detection,
        _resolve_gif_motion,
        load,
        orient,
        render,
        render_gif,
    )
    from xyzrender.config import load_config
    from xyzrender.scene import _filter_molecule_atoms, _output_converter

    configure_logging(verbose=True, debug=args.debug)

    from xyzrender.utils import parse_atom_indices

    try:
        # Normalise --hy: None | "" | "1-5,8" → None | True | [1,2,3,4,5,8] (1-indexed for API)
        hy_spec: bool | list[int] | None = None
        if args.hy is not None:
            hy_spec = True if args.hy == "" else parse_atom_indices(args.hy, one_indexed=True)

        # Preset data remains unresolved until the API knows the source context.
        definition = load_config(args.config or "default", merge_defaults=False)
        definition.update(
            {
                key: value
                for key, value in {
                    "skeletal_label_color": args.skeletal_label_color,
                    "vdw_interlocking": args.vdw_interlocking,
                    "atom_interlocking": args.atom_interlocking,
                    "vdw_outline_width": args.vdw_outline_width,
                    "vdw_outline_color": args.vdw_outline_color,
                    "h_scale": args.h_scale,
                    "vdw_h_scale": args.vdw_h_scale,
                    "cbar_unit": args.cbar_unit,
                }.items()
                if value is not None
            }
        )
        _ts_bonds = None if args.ts_bond is None else _parse_pairs(args.ts_bond, one_indexed=True)
        _nci_bonds = None if args.nci_bond is None else _parse_pairs(args.nci_bond, one_indexed=True)

        # Highlight atoms (multi-group) — convert argparse lists to tuples for render()
        _highlight: list[tuple[str, ...]] | None = None
        if args.hl is not None:
            for entry in args.hl:
                if len(entry) > 2:
                    p.error(f"--hl takes 1-2 arguments (ATOMS [COLOR]), got {len(entry)}")
            _highlight = [tuple(e) for e in args.hl]

        _radius_scale = (
            [(selector, float(factor)) for selector, factor in args.radius_scale]
            if args.radius_scale is not None
            else None
        )
    except (ValueError, FileNotFoundError) as exc:
        p.error(str(exc))

    # Output path defaults and validation
    base = _basename(args.input, from_stdin)
    if not args.output:
        args.output = f"{base}.svg"

    try:
        _output_converter(Path(args.output))
    except ValueError as exc:
        p.error(str(exc))

    motion: dict[str, Any] = {
        "gif_rot": args.gif_rot or None,
        "gif_bounce": args.gif_bounce,
        "gif_trj": args.gif_trj,
        "gif_ts": args.gif_ts,
        "gif_vib": args.gif_vib,
        "gif_diffuse": args.gif_diffuse,
        "vib_frames": args.vib_frames,
        "vib_scale": args.vib_scale,
        "diffuse_rot": args.diffuse_rot,
        "gif_fps": args.gif_fps,
        "rot_frames": args.rot_frames,
        "diffuse_frames": args.diffuse_frames,
    }
    try:
        _, _, _, has_vibration = _resolve_gif_motion(**motion, has_filter=bool(args.only or args.exclude))
    except ValueError as exc:
        p.error(str(exc))

    wants_gif = has_vibration or args.gif_rot or args.gif_trj or args.gif_diffuse or args.gif_bounce is not None

    # Validate --smi usage
    if args.smi and args.input:
        p.error("--smi cannot be combined with a positional input file")

    _supercell = tuple(args.supercell) if args.supercell is not None else (1, 1, 1)

    if wants_gif:
        gif_path = args.gif_output or f"{base}.gif"
        if Path(gif_path).suffix.lower() != ".gif":
            p.error(f"GIF output must have .gif extension, got: {gif_path!r}")

    # --- Load molecule ---
    needs_ts = _needs_ts_detection(
        args.ts_detect or args.gif_ts,
        manual_pairs=_ts_bonds,
        configured_pairs=definition.get("ts_bonds", ()),
    )

    source_options: dict[str, Any] = {
        "charge": args.charge,
        "multiplicity": args.multiplicity,
        "kekule": args.kekule,
        "rebuild": args.rebuild,
        "mol_frame": args.mol_frame,
        "ts_frame": args.ts_frame,
        "nci_detect": args.nci_detect,
        "cell": args.cell,
        "bohr": True if args.bohr else None,
        "camera": args.orient is None,
        "ensemble": args.ensemble,
        "trajectory": args.gif_trj,
        "var_atoms": args.var_atoms,
        "unwrap": args.unwrap,
        "align_atoms": args.align_atoms,
        "ensemble_color": args.ensemble_color,
        "ensemble_opacity": args.opacity,
        "auto_align": args.align,
        "protein": args.protein,
    }
    source_options = {key: value for key, value in source_options.items() if value is not None}
    try:
        mol = load(
            args.smi or (sys.stdin if from_stdin else args.input),
            smiles=bool(args.smi),
            **source_options,
            ts_detect=needs_ts if args.gif_vib is None else False,
            vibration_mode=(args.gif_vib if args.gif_vib is not None else 0) if has_vibration else None,
            vibration_frames=args.vib_frames if has_vibration else None,
        )
        animation_mol = mol
        if args.gif_vib is not None and needs_ts:
            # Explicit static TS analysis and a normal mode are distinct
            # source requests; each uses the same API-owned load policy.
            mol = load(args.input, **source_options, ts_detect=True)
    except ValueError as e:
        p.error(str(e))

    if args.smi:
        xyz_path = Path(args.output).with_suffix(".xyz")
        mol.to_xyz(xyz_path, title=args.smi)
        logger.info("3D geometry written to %s", xyz_path)

    deferred_only = args.only or None
    deferred_exclude = args.exclude or None
    if (args.only or args.exclude) and mol.protein is None:
        try:
            mol = _filter_molecule_atoms(mol, only=deferred_only, exclude=deferred_exclude)
            deferred_only = None
            deferred_exclude = None
        except (TypeError, ValueError) as e:
            p.error(str(e))

    if not has_vibration:
        animation_mol = mol

    # Resolve hull argument string → type for render().
    # Actual detection happens inside render() after crystal images / supercell.
    _hull_arg: bool | str | list[int] | list[list[int]] | None = None
    if args.hull is not None:
        if args.hull in (["rings"], ["ring"]):
            _hull_arg = "rings"
        elif args.hull in (["metals"], ["metal"]):
            _hull_arg = "metals"
        elif args.hull in (["faces"], ["face"]):
            _hull_arg = "faces"
        elif args.hull in (["pores"], ["pore"]):
            _hull_arg = "pores"
        elif not args.hull:
            _hull_arg = True
        else:
            # Must be numeric atom indices — validate before parsing.
            _valid_modes = ("rings", "ring", "metals", "metal", "faces", "face", "pores", "pore")
            for g in args.hull:
                if g in _valid_modes:
                    p.error(f"--hull {g}: did you mean '--hull {g}'? (no other arguments alongside mode names)")
                if not any(c.isdigit() for c in g):
                    p.error(
                        f"--hull {g!r}: expected 'faces', 'rings', 'metals', 'pores', or atom indices (e.g. '1-6 7-12')"
                    )
            try:
                _hull_arg = [parse_atom_indices(g, one_indexed=True) for g in args.hull]
            except ValueError as exc:
                p.error(str(exc))

    # Pre-load overlay(s) once so render() + render_gif() don't each load them from disk.
    if args.overlay:
        loaded_overlays = []
        try:
            for ov_path in args.overlay:
                loaded_overlays.extend(
                    _load_overlay_mols(
                        mol,
                        ov_path,
                        ts_detect=args.overlay_ts,
                        protein=False if args.protein is False else None,
                    )
                )
        except (ValueError, FileNotFoundError) as exc:
            p.error(str(exc))
        args.overlay = loaded_overlays[0] if len(loaded_overlays) == 1 else loaded_overlays

    overlay_overrides: dict = {}
    if args.overlay_ts_bond is not None:
        try:
            overlay_overrides["ts_bonds"] = _parse_pairs(args.overlay_ts_bond)
        except ValueError as exc:
            p.error(str(exc))
    if args.overlay_unbond:
        overlay_overrides["unbond"] = _flatten_specs(args.overlay_unbond)
    if args.overlay_bond:
        overlay_overrides["bond"] = _flatten_specs(args.overlay_bond)
    if args.overlay_show:
        overlay_overrides["show"] = list(args.overlay_show)
    if args.overlay_atom_scale is not None:
        overlay_overrides["atom_scale"] = args.overlay_atom_scale
    if args.overlay_bond_width is not None:
        overlay_overrides["bond_width"] = args.overlay_bond_width
    if overlay_overrides:
        definition["overlay"] = {**(definition.get("overlay") or {}), **overlay_overrides}

    # --- Measurements (terminal output only) ---
    if args.measure is not None:
        from xyzrender.api import _measurement_graph
        from xyzrender.measure import _measure_graph, _measurement_modes, _print_measurement_results

        modes = args.measure if args.measure else ["all"]
        try:
            canonical = _measurement_modes(modes)
        except ValueError as exc:
            p.error(f"--measure: {exc}")
        meas_graph = _measurement_graph(mol)
        if mol.protein is not None and (deferred_only is not None or deferred_exclude is not None):
            from xyzrender.types import Molecule as _Molecule

            try:
                meas_graph = _filter_molecule_atoms(
                    _Molecule(graph=meas_graph), only=deferred_only, exclude=deferred_exclude
                ).graph
            except (TypeError, ValueError) as exc:
                p.error(str(exc))
        _print_measurement_results(meas_graph, _measure_graph(meas_graph, canonical))

    _stereo: bool | list[str] = False
    if args.stereo is not None:
        _stereo = [part.strip() for part in args.stereo.split(",")] if args.stereo else True

    # --- align-atoms: pass through as a selector string ---
    # The full selector grammar applies — numeric ranges ("1,2-5"),
    # element symbols ("Fe,P"), and categories ("M", "L", "het") are all
    # resolved per-graph by xyzrender.selectors.resolve_atom_indices.
    _align_atoms: list[int] | str | None = args.align_atoms

    # --- Interactive viewer (operates on the reference frame only) ---
    if args.interactive:
        if args.ref is not None and Path(args.ref).is_file():
            logger.warning(
                "--ref %s already exists — skipping interactive viewer (reference orientation will be used)",
                args.ref,
            )
        else:
            # Pre-loaded overlay (if any) receives the same rigid rotation so its
            # geometry tracks the base under --no-align.  With Kabsch alignment
            # this is a harmless no-op (Kabsch re-aligns).
            from xyzrender.types import Molecule

            _also = (
                [args.overlay]
                if isinstance(args.overlay, Molecule)
                else ([m for m in args.overlay if isinstance(m, Molecule)] if isinstance(args.overlay, list) else [])
            )
            if animation_mol is not mol:
                _also.append(animation_mol)
            orient(mol, also=_also, viewer=args.viewer)
            if not mol.oriented:
                sys.exit(1)

    # Convert lexical numbers; selectors remain unresolved API requests.
    _opacity_specs: list[tuple[str | list[int], float]] | None = None
    if args.atom_opacity is not None:
        _opacity_specs = []
        for selector, value in args.atom_opacity:
            try:
                _opacity_specs.append((selector, float(value)))
            except ValueError as exc:
                p.error(f"--atom-opacity: value must be a number, got {value!r}: {exc}")

    common: dict[str, Any] = {
        "config": definition,
        "canvas_size": args.canvas_size,
        "atom_scale": args.atom_scale,
        "radius_scale": _radius_scale,
        "bond_width": args.bond_width,
        "atom_stroke_width": args.atom_stroke_width,
        "bond_color": args.bond_color,
        "bond_outline_color": args.bond_outline_color,
        "bond_outline_width": args.bond_outline_width,
        "ts_color": args.ts_color,
        "ts_element": args.ts_element,
        "ts_dash": args.ts_dash,
        "ts_width": args.ts_width,
        "nci_color": args.nci_color,
        "nci_element": args.nci_element,
        "nci_dash": args.nci_dash,
        "nci_width": args.nci_width,
        "background": args.background,
        "transparent": args.transparent,
        "gradient": args.grad,
        "gradient_bands": args.gradient_bands,
        "hue_shift_factor": args.hue_shift_factor,
        "light_shift_factor": args.light_shift_factor,
        "saturation_shift_factor": args.saturation_shift_factor,
        "fog": args.fog,
        "fog_strength": args.fog_strength,
        "fog_color": args.fog_color,
        "label_font_size": args.label_size,
        "vdw_opacity": args.vdw_opacity,
        "vdw_scale": args.vdw_scale,
        "atom_gradient_strength": args.atom_gradient_strength,
        "bond_gradient_strength": args.bond_gradient_strength,
        "vdw_gradient_strength": args.vdw_gradient_strength,
        "hide_bonds": args.no_bonds,
        "unbond": _flatten_specs(args.unbond) or None,
        "bond": _flatten_specs(args.bond) or None,
        "haptic": args.haptic,
        "hy": hy_spec,
        "no_hy": args.no_hy,
        "bo": args.bo,
        "orient": args.orient,
        "rot": args.rot,
        "ts_bonds": _ts_bonds,
        "nci_bonds": _nci_bonds,
        "vdw": True if args.vdw == "" else args.vdw,
        "idx": (args.idx or "sn") if args.idx is not None else None,
        "atom_opacity": _opacity_specs,
        "labels": args.label_specs,
        "label_file": args.label,
        "stereo": _stereo,
        "stereo_style": args.stereo_style,
        "mol_color": args.mol_color,
        "highlight": _highlight,
        "cmap": args.cmap,
        "bond_cmap": args.bond_cmap,
        "cmap_range": tuple(args.cmap_range) if args.cmap_range else None,
        "cmap_palette": args.cmap_palette,
        "cmap_symm": args.cmap_symm,
        "cbar": args.cbar,
        "regions": args.region,
        "bond_color_by_element": args.bond_by_element,
        "bond_gradient": args.bond_gradient,
        "dof": args.dof,
        "dof_strength": args.dof_strength,
        "glow": args.glow,
        "glow_strength": args.glow_strength,
        "no_cell": args.no_cell,
        "axes": args.axes,
        "axis": args.axis,
        "supercell": _supercell,
        "ghosts": args.ghosts,
        "cell_color": args.cell_color,
        "cell_width": args.cell_width,
        "ghost_opacity": args.ghost_opacity,
        "unwrap": args.unwrap,
        "cube": args.cube,
        "cube_map": args.cube_map,
        "cube_color": args.cube_color,
        "mo": args.mo,
        "dens": args.dens,
        "esp": args.esp,
        "nci": args.nci_surf,
        "nci_mode": args.nci_mode,
        "iso": args.iso,
        "surface_style": args.surface_style,
        "surface_bands": args.surface_bands,
        "surface_gradient_strength": args.surface_gradient_strength,
        "surface_outline_width": args.surface_outline_width,
        "surface_outline_color": args.surface_outline_color,
        "surf": True if args.surf == "" else args.surf,
        "surf_color": args.surf_color,
        "surf_probe": args.surf_probe,
        "surf_layer": args.surf_layer,
        "surf_opacity": args.surf_opacity,
        "void": True if args.void == "" else args.void,
        "void_color": args.void_color,
        "void_probe": args.void_probe,
        "void_opacity": args.void_opacity,
        "opacity": args.opacity,
        "overlay": args.overlay,
        "overlay_color": args.overlay_color,
        "align_atoms": _align_atoms,
        "auto_align": args.align,
        "vector": args.vector,
        "vector_scale": args.vector_scale,
        "hull": _hull_arg,
        "hull_color": args.hull_color,
        "hull_opacity": args.hull_opacity,
        "hull_edge": args.hull_edge,
        "hull_edge_width_ratio": args.hull_edge_width_ratio,
        "hull_color_type": args.hull_color_type,
        "pore": args.pore,
        "ring_max_size": args.ring_max_size,
        "ring_min_size": args.ring_min_size,
        "face_planarity": args.face_planarity,
        "pore_color": args.pore_color,
        "pore_opacity": args.pore_opacity,
        "hide_metals": args.hide_metals,
        "ref": args.ref,
        "protein_style": args.protein_style,
        "protein_color": args.protein_color,
        "protein_opacity": args.protein_opacity,
        "protein_outline_width": args.protein_outline_width,
        "protein_outline_color": args.protein_outline_color,
        "focus": args.focus,
        "sidechains": args.sidechains,
        "ligand_color": args.ligand_color,
        "pocket_labels": args.pocket_labels,
        "sidechain_blend": args.sidechain_blend,
        "only": deferred_only,
        "exclude": deferred_exclude,
        "pocket": _pocket,
    }

    # --- Render static SVG ---
    try:
        render(
            mol,
            **common,
            output=args.output,
        )
    except (ValueError, FileNotFoundError) as e:
        p.error(str(e))

    # --- GIF output ---
    if wants_gif:
        try:
            render_gif(
                animation_mol,
                **common,
                **motion,
                diffuse_noise=args.diffuse_noise,
                diffuse_bonds=args.diffuse_bonds,
                diffuse_reverse=not args.diffuse_forward,
                anchor=args.anchor,
                output=gif_path,
                vib_label=args.vib_label,
                ts_frame=args.ts_frame,
                trj_bonds=args.trj_bonds,
                var_atoms=args.var_atoms,
            )
        except (ValueError, FileNotFoundError) as e:
            p.error(str(e))


if __name__ == "__main__":
    main()
