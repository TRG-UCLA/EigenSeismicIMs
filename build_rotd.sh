#!/bin/sh
# Definition of the horizontal component (Section 3.6 of the paper, Section R6 of the technical report):
# numbers and tables from the stored catalogs. Needs no ground-motion files.
# Run from the paper folder after build_smf.sh (see README.md):
#   sh build_rotd.sh
set -e
python3 code/paper_results_rotd.py code/catalog_rec.npz code/catalog_rotd.npz code/catalog_smf.npz code/catalog_rotd_smf.npz \
        code/catalog_rotd_ida.npz results/results_rec.json results/results_smf.json results
# paper_tables_rotd.py checks its macro names against numbers.tex, numbers_rec.tex and numbers_smf.tex.
python3 code/paper_tables_rotd.py results gen
