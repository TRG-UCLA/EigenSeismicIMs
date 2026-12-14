# Code and data for "Multi-criteria selection of seismic intensity measures as a generalized eigenproblem: Optimal composites, vector dimension, and optimality factors"

Ertugrul Taciroglu (University of California, Los Angeles; etacir@ucla.edu) and Ömer Faruk Nemutlu (Bingol University; University of California, Los Angeles)

Version 1.1, 14 December 2026. DOI of the archive (all versions): 10.5281/zenodo.25127222; version 1.0 of 12 December 2026 has the DOI 10.5281/zenodo.25127223. Version 1.1 adds the supplementary tables of the paper (`report/SupplementaryTables.pdf`); code, data and results are unchanged. The paper has been submitted to *Earthquake Engineering & Structural Dynamics*. Repository: https://github.com/TRG-UCLA/EigenSeismicIMs.

This archive holds the scripts and the stored results that produce every number, table, and figure of the paper and of its supplementary tables, the supplementary tables themselves (Tables S1 to S16, to which the paper refers), and a technical report that documents the models and gives further analyses.

## Contents

| Folder or file | What it holds |
|---|---|
| `code/gm_sim.py`, `code/make_catalog_os.py` | Stochastic point-source simulation of 16,000 ground motions and the analyses of the eight-story shear building (OpenSeesPy) |
| `code/osmodel.py` | The shear building: the MDOF-LU model of the NHERI SimCenter backend applications, re-implemented in OpenSeesPy |
| `code/make_catalog_rec.py`, `code/make_catalog_smf.py`, `code/make_catalog_rotd.py` | The same for recorded motions of the PEER NGA database: shear building, steel frame, and two-component (RotD50) intensity measures |
| `code/smf4_collapse_frame/` | The four-story steel moment frame: an OpenSeesPy translation of the Tcl model `SMF4B.tcl` distributed by Elkady and Lignos (github.com/amaelkady/OpenSEES_Models_SMF, commit fa44621), with the checks against the original files, the incremental dynamic analyses, and its own README. Its folder `tcl_check/` holds the original files, their runs in OpenSees (Tcl), and the comparison |
| `code/cim.py`, `code/suite_stats.py`, `code/collapse_cim.py` | The formulation: moments, the generalized eigenproblem, vector IMs, the collapse criterion |
| `code/paper_results*.py`, `code/paper_tables*.py`, `code/paper_figs*.py` | The statistical analyses, and the scripts that write the numbers, tables, and figures |
| `code/catalog_*.npz` | Stored catalogs: intensity measures and demands of every analysis (16,000 simulated motions; 3,315 recorded components on the shear building; 500 on the frame), the two-component measures, and the intensity measures and spectra that the statistics of the frame take from the record files beyond those of its catalog (`catalog_smf_spectra.npz`) |
| `results/` | Stored results (JSON), the collapse intensities of the 44 far-field components, and lists of the recordings used (`recorded_suite.csv`, `frame_suite.csv`, `collapse_records.csv`) |
| `gen/`, `figs/` | The numbers and tables as they enter the paper, its supplementary tables, and the technical report (LaTeX), and the figures |
| `report/SupplementaryTables.pdf` | Supplementary tables of the paper: Tables S1 to S16, which the paper cites by these numbers. Nine pages of tables with their captions |
| `report/TechnicalReport.pdf` | Technical report: the propositions of the paper with full proofs, the documentation of the two structural models, of the ground-motion simulation and of their checks, and analyses that go beyond those of the paper. Its numbers carry the prefix R; sixteen of its tables are the supplementary tables of the paper |
| `build_smf.sh`, `build_rotd.sh`, `build_checks.sh` | Sequences for the frame, for the two-component measures, and for the checks of record-set design, response regime, sufficiency tests, hazard estimates without a functional form, a larger candidate set, and damping (`code/paper_results_checks.py`, `code/damping_check.py`) |
| `code/test_os.py`, `code/fig_hyst_data.py` | A short test of the shear-building model, and the run behind the hysteresis loop of the model figure (`results/hyst.npz`) |
| `LICENSE`, `CITATION.cff` | GNU General Public License, version 3; how to cite |

## What is not included

The recorded acceleration histories are those of the PEER NGA database (ngawest2.berkeley.edu) and are not redistributed here. The catalogs and the CSV files list the record sequence number and the component of every motion used. Record metadata (magnitude, distance, lowest usable frequency, tabulated spectra) were taken from the file `Databases/NGA_W1_meta_data.mat` of github.com/bakerjw/CS_Selection (commit 69ee206).

## How to rebuild

Numbers, tables, and figures from the stored catalogs. No ground-motion file and no OpenSees are needed (about 20 minutes on 2 cores):

    python code/paper_results.py     code/catalog_os.npz results
    python code/paper_tables.py      results gen code/catalog_os.npz
    python code/paper_results_rec.py code/catalog_rec.npz code/catalog_os.npz results
    python code/paper_tables_rec.py  results gen
    python code/paper_figs.py        code/catalog_os.npz results figs
    sh build_smf.sh
    sh build_rotd.sh
    sh build_checks.sh

Run them in this order, from the top folder of the archive. They rewrite the files of `results/`, `gen/`, and `figs/`. In a test with the versions listed below, the rewritten numbers and tables of `gen/` were identical to the stored ones, and the rewritten results differed from the stored ones in the last digits only. The catalog of the simulated suite from scratch (16,000 analyses, about 27 minutes on 2 cores; needs OpenSeesPy; in a test, 24 of the 27 arrays came out identical to the stored ones and the other three to a relative difference of 4e-11 or better):

    python code/make_catalog_os.py 16000 code/catalog_os.npz 2

The catalogs of the recorded suites need the record files and the metadata file; the commands are in the docstrings of `make_catalog_rec.py`, `make_catalog_smf.py`, `make_catalog_rotd.py`, and `smf4_collapse_frame/ida_capacity.py`. With the folder of the record files as argument, `sh build_smf.sh <folder with the NGA#### folders>` computes `code/catalog_smf_spectra.npz` again from the records.

Versions used: Python 3.13, numpy 2.5, scipy 1.18, scikit-learn 1.9, matplotlib 3.11, OpenSeesPy 3.8.0.

Comments in the scripts that name tables and sections refer to the paper as submitted in December 2026 and, with the prefix R, to the technical report.

## For users of the distributed steel-frame model

Four things were found while translating `SMF4B.tcl` (details in `code/smf4_collapse_frame/README.md` and in Section R5 of the technical report): (i) run as distributed, the file applies the gravity loads twice; adding `loadConst -time 0.0` after the static step that follows the eigenvalue analysis applies them once, and the published collapse capacity corresponds to loads applied once; (ii) the file for the bare frame gives the beams 1.4 times their bare stiffness, so its first period is 1.43 s and not the 1.51 s published for the bare frame; (iii) every column spring is created with the relations for beams with reduced sections; (iv) two additions, neither of which changes the model, were needed to run the files in OpenSees 3.8.0. The analyses of the paper apply the gravity loads once and retain (ii) and (iii).

## License and citation

GNU General Public License, version 3 (`LICENSE`); the frame model derives from files distributed under that license. Please cite the paper and this archive (`CITATION.cff`).
