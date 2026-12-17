#!/usr/bin/env bash
# Generate all example outputs from sample structures.

set -euo pipefail

OUT="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
DIR="$OUT/structures"
IMG="$OUT/images"
mkdir -p "$IMG"

echo "=== Presets ==="
xyzrender "$DIR/caffeine.xyz" -o "$IMG/caffeine_default.svg"
xyzrender "$DIR/caffeine.xyz" -o "$IMG/caffeine_default.png"
xyzrender "$DIR/caffeine.xyz" --config flat -o "$IMG/caffeine_flat.svg"
xyzrender "$DIR/caffeine.xyz" --config graph -o "$IMG/caffeine_graph.svg"
xyzrender "$DIR/caffeine.xyz" --config paton -o "$IMG/caffeine_paton.svg"
xyzrender "$DIR/caffeine.xyz" --config skeletal -o "$IMG/caffeine_skeletal.svg"
xyzrender "$DIR/caffeine.xyz" --config bubble --hy -o "$IMG/caffeine_bubble.svg"
xyzrender "$DIR/caffeine.xyz" --config cartoon -o "$IMG/caffeine_cartoon.svg"
xyzrender "$DIR/caffeine.xyz" --config vdw -o "$IMG/caffeine_vdw.svg"
xyzrender "$DIR/caffeine.xyz" --config vdw --gradient bands -o "$IMG/caffeine_vdw_bands.svg"
xyzrender "$DIR/caffeine.xyz" --config tube -o "$IMG/caffeine_tube.svg"
xyzrender "$DIR/caffeine.xyz" --config wire -o "$IMG/caffeine_wire.svg"
xyzrender "$DIR/caffeine.xyz" --config pmol -o "$IMG/caffeine_pmol.svg"
xyzrender "$DIR/caffeine.xyz" --config mtube -o "$IMG/caffeine_mtube.svg"
xyzrender "$DIR/caffeine.xyz" --config btube -o "$IMG/caffeine_btube.svg"
xyzrender "$DIR/mnh.xyz" --config mtube -o "$IMG/mnh_mtube.svg" --unbond pi --hy
xyzrender "$DIR/mnh.xyz" -o "$IMG/mnh_haptic.svg" --haptic
xyzrender "$DIR/mnh.xyz" -o "$IMG/mnh.svg"

echo "=== Style regions ==="
xyzrender "$DIR/caffeine.xyz" --region "1-3,5,10,11" tube -o "$IMG/caffeine_region.svg"
xyzrender "$DIR/caffeine.xyz" --region "1-3,5,10,11" tube --region "6,7,13,14" bubble -o "$IMG/caffeine_two_region.svg"
xyzrender "$DIR/bimp.v000.xyz" --no-orient --region "84-165" tube --nci --hl "84-165" --vdw "84-165" -o "$IMG/bimp_regions.svg"
xyzrender "$DIR/pd_cage.xyz" --no-orient --config mtube --region "139-149" paton --unbond Pd -o "$IMG/pd_cage_mtube.svg"

echo "=== Display options ==="
xyzrender "$DIR/ethanol.xyz" --hy -o "$IMG/ethanol_all_h.svg"           # all H
xyzrender "$DIR/ethanol.xyz" --hy "7-9" -o "$IMG/ethanol_some_h.svg"   # specific H atoms
xyzrender "$DIR/ethanol.xyz" --no-hy -o "$IMG/ethanol_no_h.svg"        # no H
xyzrender "$DIR/benzene.xyz" --hy -o "$IMG/benzene.svg"                 # aromatic
xyzrender "$DIR/caffeine.xyz" --bo -k -o "$IMG/caffeine_kekule.svg"    # Kekule bond orders

echo "=== VdW spheres ==="
xyzrender "$DIR/asparagine.xyz" --hy --vdw -o "$IMG/asparagine_vdw.svg"  # all atoms
xyzrender "$DIR/asparagine.xyz" --hy --vdw "1-6" -o "$IMG/asparagine_vdw_partial.svg"  # some atoms
xyzrender "$DIR/asparagine.xyz" --hy --vdw --config paton -o "$IMG/asparagine_vdw_paton.svg"  # all atoms

echo "=== QM output files ==="
xyzrender "$DIR/bimp.out" -o "$IMG/bimp_qm.svg" 
xyzrender "$DIR/mn-h2.log" -o "$IMG/mn-h2_qm.svg" --ts

echo "=== Input files ==="
xyzrender "$DIR/ala_phe_ala.pdb" -o "$IMG/ala_phe_ala.svg"
xyzrender --smi "C1CCCCC1" --hy -o "$IMG/cyclohexane_smi.svg"

echo "=== TS and NCI options ==="
xyzrender "$DIR/sn2.out" --ts-bond "1-2" -o "$IMG/sn2_ts_man.svg"
xyzrender "$DIR/sn2.out" --ts --hy -o "$IMG/sn2_ts.svg"
xyzrender "$DIR/bimp.out" --nci -o "$IMG/bimp_nci.svg"
xyzrender "$DIR/bimp.out" --nci hb -o "$IMG/bimp_nci_hb.svg"
xyzrender "$DIR/Hbond.xyz" --hy --nci-bond "8-9" -o "$IMG/nci_man.svg"  # specific NCI bond only
xyzrender "$DIR/Hbond.xyz" --hy --nci -o "$IMG/nci.svg"  # specific NCI bond only
xyzrender "$DIR/bimp.out" --ts --nci --vdw "84-169" --ts-color magenta --nci-color teal -o "$IMG/bimp_ts_nci_custom.svg"

echo "=== Annotations & measurements ==="
xyzrender "$DIR/caffeine.xyz" --idx -o "$IMG/caffeine_idx.svg" 
xyzrender "$DIR/caffeine.xyz" --idx n --hy --label-size 25 -o "$IMG/caffeine_idx_n.svg" 
xyzrender "$DIR/caffeine.xyz" --hy --cmap "$DIR/caffeine_charges.txt" -o "$IMG/caffeine_cmap.svg" --gif-rot -go "$IMG/caffeine_cmap.gif"
xyzrender "$DIR/caffeine.xyz" --hy --cmap "$DIR/caffeine_charges.txt" -o "$IMG/caffeine_cmap.svg" --cmap-range -0.5 0.5
xyzrender "$DIR/caffeine.xyz" --hy --cmap "$DIR/caffeine_charges.txt" --cbar -o "$IMG/caffeine_cmap_colorbar.svg"
xyzrender "$DIR/caffeine_dens.cube" --esp "$DIR/caffeine_esp.cube" --cbar -o "$IMG/caffeine_esp_cbar.svg"
xyzrender "$DIR/caffeine_dens.cube" --esp "$DIR/caffeine_esp.cube" --cmap-palette coolwarm --cbar -o "$IMG/caffeine_esp_coolwarm.svg"
xyzrender "$DIR/caffeine_dens.cube" --esp "$DIR/caffeine_esp.cube" --cmap-palette coolwarm --cmap-range -0.03 0.03 --cbar -o "$IMG/caffeine_esp_cmap_range.svg"
xyzrender "$DIR/caffeine_dens.cube" --esp "$DIR/caffeine_esp.cube" --cmap-palette batlow --cbar -o "$IMG/caffeine_esp_batlow.svg"
xyzrender "$DIR/caffeine_dens.cube" --esp "$DIR/caffeine_esp.cube" --cmap-palette roma --cbar -o "$IMG/caffeine_esp_roma.svg"
xyzrender "$DIR/caffeine_dens.cube" --esp "$DIR/caffeine_esp.cube" --cmap-palette vik --cbar -o "$IMG/caffeine_esp_vik.svg"
xyzrender "$DIR/caffeine_dens.cube" --esp "$DIR/caffeine_esp.cube" --cmap-palette bam --cbar -o "$IMG/caffeine_esp_bam.svg"
xyzrender "$DIR/caffeine_dens.cube" --esp "$DIR/caffeine_esp.cube" --cmap-palette managua --cbar -o "$IMG/caffeine_esp_managua.svg"
xyzrender "$DIR/caffeine.xyz" -l 13 6 9 4 t -l 1 a -l 14 d -l 7 12 8 a -l 11 d -o "$IMG/caffeine_dihedral.svg"
xyzrender "$DIR/caffeine.xyz" -l 1 best -l 2 "NBO: 0.4" -o "$IMG/caffeine_labels.svg"
xyzrender "$DIR/sn2.out" --ts --label "$DIR/sn2_label.txt" -o "$IMG/sn2_ts_label.svg" --label-size 40

echo "=== Stereochemistry ==="
xyzrender "$DIR/isothio_xtb.xyz" -c 1 --stereo -o "$IMG/isothio_stereo.svg"
xyzrender "$DIR/mn-h2.log" --ts --stereo --no-orient -o "$IMG/mn-h2_ts_stereo.svg"

echo "=== Molecular orbitals ==="
xyzrender "$DIR/caffeine_lumo.cube" --mo --cube-color maroon teal --opacity 0.8 --surface-outline-width 5 -o "$IMG/caffeine_lumo.svg"
xyzrender "$DIR/caffeine_homo.cube" --mo --hy --iso 0.03 -o "$IMG/caffeine_homo_iso_hy.svg"
xyzrender "$DIR/caffeine_homo.cube" --mo -o "$IMG/caffeine_homo.svg" --gif-rot -go "$IMG/caffeine_homo.gif"

echo "=== Surface styles ==="
xyzrender "$DIR/caffeine_homo.cube" --mo --surface-style mesh -o "$IMG/caffeine_homo_mesh.svg"
xyzrender "$DIR/caffeine_homo.cube" --mo --surface-style contour -o "$IMG/caffeine_homo_contour.svg"
xyzrender "$DIR/caffeine_homo.cube" --mo --surface-style dot -o "$IMG/caffeine_homo_dot.svg"
xyzrender "$DIR/caffeine_dens.cube" --dens --surface-style contour -o "$IMG/caffeine_dens_contour.svg"
xyzrender "$DIR/caffeine_dens.cube" --esp "$DIR/caffeine_esp.cube" --surface-style mesh -o "$IMG/caffeine_esp_mesh.svg"
xyzrender "$DIR/base-pair-dens.cube" --nci-surf "$DIR/base-pair-grad.cube" --surface-style mesh -o "$IMG/base-pair-nci_mesh.svg"

echo "=== Density surface ==="
xyzrender "$DIR/caffeine_dens.cube" --dens --iso 0.01 -o "$IMG/caffeine_dens_iso.svg"
xyzrender "$DIR/caffeine_dens.cube" --dens --cube-color teal --opacity 0.75 -o "$IMG/caffeine_dens_custom.svg"
xyzrender "$DIR/caffeine_dens.cube" --dens -o "$IMG/caffeine_dens.svg" --gif-rot -go "$IMG/caffeine_dens.gif"

echo "=== ESP surface ==="
xyzrender "$DIR/caffeine_dens.cube" --esp "$DIR/caffeine_esp.cube" -o "$IMG/caffeine_esp.svg" --gif-rot -go "$IMG/caffeine_esp.gif"
xyzrender "$DIR/caffeine_dens.cube" --esp "$DIR/caffeine_esp.cube" --iso 0.005 --opacity 0.75 -o "$IMG/caffeine_esp_custom.svg"

echo "=== Molecular surfaces & internal cavities ==="
xyzrender "$DIR/caffeine.xyz" --surf -o "$IMG/caffeine_surf.svg"
xyzrender "$DIR/pd_cage.xyz" --no-orient --config mtube --unbond Pd --only 1-138 --void -o "$IMG/pd_cage_void.svg"
xyzrender "$DIR/pd_cage.xyz" --no-orient --config mtube --unbond Pd --only 1-138 --surf --surface-style creased -o "$IMG/pd_cage_surf_creased.svg"

echo "=== GIF animations ==="
xyzrender "$DIR/caffeine.xyz" -o "$IMG/caffeine_gif.svg" --gif-rot -go "$IMG/caffeine.gif"
xyzrender "$DIR/caffeine.xyz" -o "$IMG/caffeine_xy.svg" --gif-rot xy -go "$IMG/caffeine_xy.gif"
xyzrender "$DIR/caffeine.xyz" -o "$IMG/caffeine_bounce_50.svg" --gif-bounce 50 -go "$IMG/caffeine_bounce_50.gif"
xyzrender "$DIR/bimp.out" -o "$IMG/bimp_rot.svg" --gif-rot --gif-ts --vdw 84-169 -go "$IMG/bimp.gif"
xyzrender "$DIR/bimp.out" -o "$IMG/bimp_trj.svg" --gif-trj --ts -go "$IMG/bimp_trj.gif"
xyzrender "$DIR/sn2.v000.xyz" --gif-trj --trj-bonds -go "$IMG/sn2_trj_bonds.gif"
xyzrender "$DIR/mn-h2.log" -o "$IMG/mn-h2_gif.svg" --gif-ts -go "$IMG/mn-h2.gif"
xyzrender "$DIR/bimp.out" -o "$IMG/bimp_ts_nci.svg" --ts --gif-trj --vdw 84-169 --nci -go "$IMG/bimp_nci_trj.gif"
xyzrender "$DIR/bimp.out" -o "$IMG/bimp_ts_nci.svg" --gif-ts --gif-rot --vdw 84-169 --nci -go "$IMG/bimp_nci_ts.gif"

echo "=== Diffuse ==="
xyzrender "$DIR/caffeine.xyz" --gif-diffuse -go "$IMG/caffeine_diffuse.gif" --gif-rot xy --diffuse-rot 180

echo "=== Vector arrows ==="
xyzrender "$DIR/ethanol.xyz" --vector "$DIR/ethanol_dip.json" -o "$IMG/ethanol_dip.svg" --gif-rot -go "$IMG/ethanol_dip.gif"           # dipole at center of mass, with rotation
xyzrender "$DIR/ethanol.xyz" --hy --vector "$DIR/ethanol_forces_efield.json" --vector-scale 1.5 -o "$IMG/ethanol_forces_efield.svg" -go "$IMG/ethanol_forces_efield.gif" --gif-rot  # per-atom forces, with rotation

echo "=== Crystal / unit cell ==="
xyzrender "$DIR/caffeine_cell.xyz" --cell -o "$IMG/caffeine_cell.svg" --no-orient --gif-rot -go "$IMG/caffeine_cell.gif"
xyzrender "$DIR/caffeine_cell.xyz" --cell --unwrap --no-orient -o "$IMG/caffeine_cell_unwrap.svg"  # reassemble molecules split across boundaries
xyzrender "$DIR/caffeine_cell.xyz" --cell-color maroon -o "$IMG/caffeine_cell_custom.svg" # custom edge color
xyzrender "$DIR/caffeine_cell.xyz" --supercell 2 2 1 -o "$IMG/caffeine_cell_supercell_221.svg"                      # with ghosts
xyzrender "$DIR/caffeine_cell.xyz" --supercell 2 2 1 --hy -o "$IMG/caffeine_cell_supercell_221_hy.svg"              # ghosts + all H

echo "=== Crystal / periodic structures ==="
xyzrender "$DIR/NV63.vasp" -o "$IMG/NV63_vasp.svg" --gif-rot -go "$IMG/NV63_vasp.gif"
xyzrender "$DIR/NV63.in" --no-axes -o "$IMG/NV63_qe.svg"
xyzrender "$DIR/NV63_cell.xyz" -o "$IMG/NV63_cell.svg"      
xyzrender "$DIR/NV63_cell.xyz" --no-ghosts --no-axes -o "$IMG/NV63_cell_no_ghosts.svg"       
xyzrender "$DIR/NV63_cell.xyz" --no-cell -o "$IMG/NV63_cell_no_cell.svg"       
xyzrender "$DIR/NV63_cell.xyz" --supercell 2 2 1 --no-axes -o "$IMG/NV63_cell_supercell_221.svg"                    # with ghosts
xyzrender "$DIR/NV63_cell.xyz" --axis 001 -o "$IMG/NV63_001.svg"   # looking down [001]
xyzrender "$DIR/NV63_cell.xyz" --axis 111 --gif-rot 111 -o "$IMG/NV63_111.svg" -go "$IMG/NV63_111.gif"  # look down [111], rotate around [111]
xyzrender "$DIR/roy.res" --axis 100 --unwrap -o "$IMG/roy_shelxl.svg"  # SHELXL .res (view down short a-axis; requires [shelxl])

echo "=== Highlight ==="
xyzrender "$DIR/caffeine.xyz" --hl "1-3,7" -o "$IMG/caffeine_hl.svg" --gif-rot -go "$IMG/caffeine_hl.gif"
xyzrender "$DIR/caffeine.xyz" --hl "1-3,7" lightseagreen -o "$IMG/caffeine_hl_custom.svg"
xyzrender "$DIR/caffeine.xyz" --hl "1-3,5,10,11,15,16,19,21" darkorchid --hl "4,6-9,12-14,17,18,20,22-24" teal --hy -o "$IMG/caffeine_multi_hl.svg"
xyzrender "$DIR/caffeine.xyz" --hl "1-3,5,10,11,15,16,19,21" --mol-color mediumseagreen --hy --idx n -o "$IMG/caffeine_mol_color_hl_idx.svg"

echo "=== Optional scaling ==="
xyzrender "$DIR/CoCl6.xyz" --radius-scale "Co" 2 -o "$IMG/CoCl6_scaled_Co18.svg"
xyzrender "$DIR/caffeine.xyz" --hy --radius-scale "N,O" 1.4 --radius-scale "H" 0.8 -o "$IMG/caffeine_scaled_multigroup.svg"

echo "=== Depth of field ==="
xyzrender "$DIR/caffeine.xyz" --dof --no-orient -o "$IMG/caffeine_dof.svg" --gif-rot -go "$IMG/caffeine_dof.gif" 

echo "=== Glow ==="
xyzrender "$DIR/caffeine.xyz" --glow "N,O" --glow-strength 4 -o "$IMG/caffeine_glow.svg"

echo "=== Overlays ==="
xyzrender "$DIR/isothio_xtb.xyz" --overlay "$DIR/isothio_uma.xyz" -c 1 --hy -o "$IMG/isothio_overlay.svg" --gif-rot -go "$IMG/isothio_overlay.gif"
xyzrender "$DIR/isothio_xtb.xyz" --overlay "$DIR/isothio_uma.xyz" -c 1 -o "$IMG/isothio_overlay_custom.svg" --no-orient --overlay-color green -a 2
xyzrender "$DIR/isothio_xtb.xyz" --overlay "$DIR/isothio_uma.xyz" -c 1 --hy --align-atoms "1,2,3" -o "$IMG/isothio_overlay_align.svg"
xyzrender "$DIR/isothio_xtb.xyz" --overlay "$DIR/isothio_fused.xyz" -c 1 --hy -o "$IMG/isothio_overlay_cross.svg" --gif-rot -go "$IMG/isothio_overlay_cross.gif"
xyzrender "$DIR/isothio_xtb.xyz" --overlay "$DIR/isothio_uma.xyz" -c 1 --overlay-color teal --opacity 0.5 --overlay-atom-scale 1.5 --overlay-bond-width 15 -o "$IMG/isothio_overlay_styled.svg"

xyzrender "$DIR/caffeine.xyz" --atom-opacity "1-6" 0.5 --radius-scale "4-8" 1.5 -o "$IMG/caffeine_atom_opacity.svg"

echo "=== Ensemble ==="
xyzrender "$DIR/triphenylbenzol.xyz" --ensemble -o "$IMG/triphenylbenzol_ensemble.svg" --gif-rot -go "$IMG/triphenylbenzol_ensemble.gif"
xyzrender "$DIR/triphenylbenzol.xyz" --ensemble --ensemble-color cpk -o "$IMG/triphenylbenzol_ensemble_cpk.svg"
xyzrender "$DIR/triphenylbenzol.xyz" --ensemble --align-atoms 21,22,23 --ensemble-color viridis --opacity 0.4 -o "$IMG/triphenylbenzol_ensemble_custom.svg"

echo "=== Convex hull ==="
xyzrender "$DIR/benzene.xyz" --hy --hull 1-6 -o "$IMG/benzene_ring_hull.svg" 
xyzrender "$DIR/anthracene.xyz" --hull -o "$IMG/anthracene_hull_one.svg" 
xyzrender "$DIR/anthracene.xyz" --hull 1-6 4,6-10 8,10-14 -o "$IMG/anthracene_hull.svg" --gif-rot -go "$IMG/anthracene_hull.gif"
xyzrender "$DIR/CoCl6.xyz" --hull --hull-color teal --hull-opacity 0.5 -o "$IMG/CoCl6_octahedron_hull.svg" --gif-rot -go "$IMG/CoCl6_octahedron_hull.gif"
xyzrender "$DIR/mn-h2.log" --ts --hull rings --hull-color teal -o "$IMG/mnh_hull_rings.svg"

echo "=== Metal coordination polyhedra ==="
xyzrender "$DIR/MOF-5.xyz" --hull metals --no-cell --no-bo --fog --hull-opacity 0.5 --gif-rot -go "$IMG/mof5_metals_hull.gif"
xyzrender "$DIR/zr_oxocluster.xyz" --hull metals --hull-opacity 0.5 --no-orient --gif-rot -go "$IMG/zr_oxocluster_metals_hull.gif"

echo "=== Hull faces & pores ==="
xyzrender "$DIR/buckyball.xyz" --hull faces --no-bo -o "$IMG/buckyball_faces.svg"
xyzrender "$DIR/buckyball.xyz" --pore --no-bo -o "$IMG/buckyball_pore.svg"
xyzrender "$DIR/MOF-5.xyz" --hull faces --no-cell --no-bo --fog -o "$IMG/mof5_faces.svg"
xyzrender "$DIR/MOF-5.xyz" --pore --no-cell --no-bo --fog -o "$IMG/mof5_pore.svg"
xyzrender "$DIR/MOF-5.xyz" --hull faces --pore --no-cell --no-bo --fog -o "$IMG/mof5_faces_pore.svg"
xyzrender "$DIR/MOF-5.xyz" --hull faces --pore --no-cell --no-bo --fog --gif-rot -go "$IMG/mof5_faces_pore.gif"

echo "=== Bond-order colormap ==="
# Match atom --cmap gallery: rotation GIF, one static molecule, colorbar.
# caffeine_bonds.xyz matches caffeine_bond_orders.txt atom indices (main caffeine.xyz does not).
xyzrender "$DIR/caffeine_bonds.xyz" --hy --no-bo \
  --bond-cmap "$DIR/caffeine_bond_orders.txt" \
  --cmap-range 0 3 --cmap-palette white_reverse_plasma \
  -o "$IMG/systems_bonds_caffeine.svg" --gif-rot -go "$IMG/systems_bonds_caffeine.gif"
xyzrender "$DIR/c6h6.xyz" --config "$DIR/c6h6.json" --hy --no-bo \
  --bond-cmap "$DIR/c6h6_bond_orders.txt" \
  --cmap-range 0 3 --cmap-palette white_reverse_plasma \
  -o "$IMG/systems_bonds_c6h6.svg"
# Overwrite static SVG with colorbar version (GIF already written above).
# No c6h6.json here: fixed_span fills the canvas and overlaps --cbar.
xyzrender "$DIR/caffeine_bonds.xyz" --hy --no-bo \
  --bond-cmap "$DIR/caffeine_bond_orders.txt" \
  --cmap-range 0 3 --cmap-palette white_reverse_plasma \
  --cbar --cbar-unit "Bond order" \
  -o "$IMG/systems_bonds_caffeine.svg"

echo "=== NCI surfaces ==="
# NCIPLOT (low-field RDG) — defaults: --iso 0.3, classified as low_field automatically
xyzrender "$DIR/base-pair-dens.cube" --nci-surf "$DIR/base-pair-grad.cube" -o "$IMG/base-pair-nci_surf.svg"
xyzrender "$DIR/phenol_di-dens.cube" --nci-surf "$DIR/phenol_di-grad.cube" -o "$IMG/phenol_di-nci_surf.svg"

# Multiwfn IGMH (high-field δg) — auto-classified as high_field; iso must be tuned per cube
xyzrender "$DIR/phenol_di-sl2r.cub" --nci-surf "$DIR/phenol_di-dg_inter.cub" --iso 0.005 -o "$IMG/phenol_di_igmh_inter.svg"
xyzrender "$DIR/phenol_di-sl2r.cub" --nci-surf "$DIR/phenol_di-dg_intra.cub" --iso 0.2 -o "$IMG/phenol_di_igmh_intra.svg"

echo "=== Proteins ==="
xyzrender "$DIR/7rpz.pdb" -o "$IMG/7rpz_cartoon.svg"
xyzrender "$DIR/7rpz.pdb" --surf -o "$IMG/7rpz_surf.svg"
xyzrender "$DIR/7rpz.pdb" --protein-color batlow --surf --surf-color hydrophobicity -o "$IMG/7rpz_hydro.svg"
xyzrender "$DIR/7rpz.pdb" --focus 6IC --pocket --nci --pocket-labels --ligand-color teal --surf -o "$IMG/7rpz_pocket.svg"
xyzrender "$DIR/7rpz.pdb" --overlay "$DIR/af_kras.pdb" --protein-color goldenrod --overlay-color plddt --surf -o "$IMG/7rpz_overlay_af.svg"

echo "Done! Outputs written to $IMG/"
