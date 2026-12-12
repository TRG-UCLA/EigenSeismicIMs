#!/bin/sh
# Second structure (4-story steel moment frame): numbers, tables and figure from the stored catalog and collapse results.
# Run from the paper folder after the commands for the first building (see README.md).
#   sh build_smf.sh                                      uses the stored file code/catalog_smf_spectra.npz; needs no ground-motion files
#   sh build_smf.sh <folder with the NGA#### folders>   computes the intensity measures and spectra of that file again from the records
set -e
# The checks of the translated model (code/smf4_collapse_frame/results/port_checks.json) are stored; they are made again where OpenSeesPy is installed.
if python3 -c "import openseespy.opensees" 2>/dev/null; then python3 code/smf4_collapse_frame/port_summary.py > /dev/null; else echo "OpenSeesPy not found: the stored port_checks.json is used"; fi
python3 code/paper_results_smf.py code/catalog_smf.npz code/catalog_rec.npz results/ida_p695_smf4b.json "${1:-code/catalog_smf_spectra.npz}" results
# paper_tables_smf.py also reads code/smf4_collapse_frame/results/gravity_sequence.json (stored; made by gravity_sequence.py).
python3 code/paper_tables_smf.py results gen
python3 code/paper_figs_smf.py results figs
# Table 3 of the paper (the three data sets side by side) is written from results_rec.json and results_smf.json.
python3 code/paper_tables_summary.py results gen
