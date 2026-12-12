# Comparison of the translation with runs of the original file in OpenSees (Tcl)

The analyses of the paper use a translation of `SMF4B.tcl` to OpenSeesPy (`../smf4b_model.py`). This folder holds the original
files, the runs of the original file in OpenSees (Tcl), the same runs with the translation, and the comparison.

| File | Content |
|---|---|
| `original_files_and_runs.zip` | Four folders, described below |
| `make_package.py` | Assembled the check package from a copy of the original repository: the original files, unmodified, and the check files |
| `make_reference.py` | Runs the translation through the same four sequences and writes its output with the recorder commands of the original file (`runs_translation/`) |
| `compare_with_port.py` | The comparison script that went into the check package |
| `verify_tcl_runs.py` | A second comparison, written independently of the first, from the recorder files |
| `verify_tcl_runs.json` | Stored output of `verify_tcl_runs.py`; `../../paper_tables_smf.py` reads it |

Folders of `original_files_and_runs.zip`:

| Folder | Content |
|---|---|
| `original_files/` | The 25 model and procedure files of the folder "Models and Tcl Files" of `github.com/amaelkady/OpenSEES_Models_SMF` (commit `fa44621`, A. Elkady and D. G. Lignos), unmodified, with the licence (GNU GPL v3) and the README of that repository. The ground-motion record of that folder, `NR94cnp.txt`, is not copied: recorded motions are not redistributed in this archive |
| `check_files/` | Four check copies of `SMF4B.tcl` (a first-mode pushover and the record `NR94cnp.txt`, each with the analysis sequence of the file and with the gravity loads applied once) and one check copy of `SolutionAlgorithm.tcl`. Each lists its changes in its first lines; nothing in the model definition is changed |
| `runs_opensees_tcl/` | Recorder files and logs of the four check files run in OpenSees 3.8.0 (Tcl, macOS on ARM) by O. F. Nemutlu on 25 November 2026, and the two short files that had to be loaded before each run in that build (`additions_for_opensees_3.8.0_macos/`; finding 8 of `../README.md`) |
| `runs_translation/` | Recorder files of the same four runs made with the translation in OpenSeesPy 3.8.0 |

The translation reproduces the four runs: the periods to the digits that the file prints, the gravity reactions, the
pushover curves to 0.003% of the peak base shear, and the story drifts under the record to 0.0005% of the peak (table in
`../README.md`). The runs also show that the file as distributed applies the gravity loads twice (finding 7 of `../README.md`).

To repeat the second comparison, unzip the file and run

    python3 verify_tcl_runs.py original_files_and_runs/runs_opensees_tcl original_files_and_runs/runs_translation out.json

To repeat the runs, run the four files of `check_files/` in OpenSees 3.8.0 (Tcl) in a folder that also holds the files of
`original_files/` and, for the two runs under the record, the file `NR94cnp.txt` of the original repository; and run the same four
sequences with `make_reference.py`.
