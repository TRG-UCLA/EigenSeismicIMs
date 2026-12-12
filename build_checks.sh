#!/bin/sh
# Checks (record-set design, response regime, demand hazard without a functional form, sufficiency tests,
# larger candidate set, risk-sensitivity weights, collapse intensities, damping): numbers and tables from the stored catalogs.
# Needs no ground-motion files. Run from the paper folder after build_rotd.sh (see README.md):
#   sh build_checks.sh
# results/damping_check.npz is stored; to recompute it (about 6 minutes on 2 cores, needs OpenSeesPy):
#   python3 code/damping_check.py code/catalog_os.npz results/damping_check.npz 2000 2
set -e
python3 code/paper_results_checks.py code/catalog_os.npz code/catalog_rec.npz code/catalog_smf.npz results
# paper_tables_checks.py writes Table 4 of the paper and checks its macro names against the other numbers*.tex files.
python3 code/paper_tables_checks.py results gen
