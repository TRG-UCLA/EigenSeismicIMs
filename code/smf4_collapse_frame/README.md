# Four-story steel moment frame that can collapse: OpenSeesPy translation of the Elkady-Lignos model

This folder holds the model of the second structure of the paper (Sections 3.1 and 3.7 of the paper; Section R5 of the
technical report in `report/`): a translation to OpenSeesPy 3.8.0 of the file `SMF4B.tcl` of Elkady and Lignos, the checks
of the translation, and the scripts of the incremental dynamic analyses. No Tcl is needed to run it. The paper uses
`smf4b_model.py`, the file for the bare frame as distributed, with the gravity loads applied once (finding 7 below).
The translation is called "the port" in what follows.

## Source and licence

| Item | Value |
|---|---|
| Original models | `github.com/amaelkady/OpenSEES_Models_SMF`, commit `fa44621`; files `SMF4B.tcl` (sha256 `70b49261ec917f0a…`), `SMF4CG.tcl`, `Spring_IMK.tcl`, `Spring_PZ.tcl`, `Spring_Pinching.tcl`, `Spring_Rigid.tcl`, `Spring_Zero.tcl`, `ConstructPanel_Rectangle.tcl` |
| Authors | A. Elkady and D. G. Lignos (models dated September 2019) |
| Licence | GPL-3.0. The Python files here are a translation of that work and carry GPL-3.0 too. |
| Building | 4-story office building, perimeter special moment frame with reduced-beam-section connections, downtown Los Angeles, ASCE 7-10 / AISC 2010, seismic design category Dmax, soil D |
| Frame in the model | 3 bays of 240 in; stories of 180 in and 3 × 156 in; beams W21x73 (floors 2–3) and W21x57 (floors 4–roof); columns W24x103 up to a splice at mid-height of the third story, W24x62 above; an "equivalent gravity frame" carries the rest of the gravity load for P-Delta |
| Units | kip, inch, second |

The README of the original repository states that the models date from 2019, that modelling guidelines and hysteretic models have
been updated since, and that their FM-2D software should be used for models with current guidelines.

## How the port was made

`port_smf.py` reads the model-definition part of the Tcl file as text and writes a flat Python file in which every
command (130 nodes, 74 frame elements, 56 hinge springs, 16 panel zones, and so on) is spelled out with numerical
arguments, in the original order. No Tcl interpreter is involved. The file uses only `set`, numerical `[expr ...]`
and a short list of commands; the translator stops on anything else. Arithmetic follows Tcl's rules (an integer
divided by an integer is floored). The five helper procedures were translated by hand, term by term, into
`smf_procs.py`.

Deliberate differences from the original:

1. The original perturbs every parameter with a lognormal random number of standard deviation 1e-9. The port keeps the medians.
2. The material `UVCuniaxial 666` is defined in the original but never used; it is not ported.
3. Recorders and display commands are not ported; the drivers read results directly.
4. Dynamic analysis: the original checks story drifts only when an analysis call returns; the port checks them after
   every step and stops at collapse. If no fallback restores convergence the port stops and reports `not converged`;
   the original continues with a fixed number of iterations and accepts unconverged steps.

## Files

| File | Content |
|---|---|
| `port_smf.py` | Translator from the Tcl text to a Python model file; optional `NAME=VALUE` arguments create variants |
| `smf_procs.py` | Ports of `Spring_IMK`, `Spring_PZ`, `Spring_Pinching`, `Spring_Rigid`, `Spring_Zero`, `ConstructPanel_Rectangle` |
| `smf4b_model.py` | **Port of `SMF4B.tcl` as distributed** ("bare" frame) |
| `smf4cg_model.py` | Port of `SMF4CG.tcl` as distributed (composite beams and gravity framing) |
| `smf4b_I10_model.py`, `smf4cg_I10_model.py` | Variants, not the original: beam stiffness factor `Comp_I` set to 1.0 instead of 1.4 |
| `smf4b_col2_model.py` | Variant, not the original: column hinges built with the column equations (type 2) instead of the beam equations (type 0) |
| `smf_run.py` | Drivers: eigenvalues, gravity, pushover, damping, response history with collapse detection; also returns peak story drifts, peak floor accelerations and relative input energy |
| `gmio.py` | Reader for PEER `.AT2` files |
| `ida.py` | Incremental dynamic analysis on Sa(T1), resumable, runs records in parallel |
| `ida_capacity.py` | Collapse intensity of each record by a hunt (factor 1.5 from 0.6 g) and bisection in log scale to a set tolerance; resumable; can start from the brackets of `ida.py`. This is the script behind the collapse results of the paper |
| `port_summary.py` | Collects the checks below into `results/port_checks.json`, which the paper's table script reads |
| `check_static.py`, `check_modeshape.py`, `check_hinges.py` | The checks reported below |
| `run_pushover.py`, `run_record.py`, `fig_pushover.py` | Pushover, single-record runs, pushover figure |
| `gravity_sequence.py` | Takes the model through the analysis sequence of the original file and through the one used for the paper and stores the gravity reactions, the period after gravity, the pushover curve and the response to `NR94cnp.txt` for both (finding 7) |
| `results/` | Pushover curves, the 10-record collapse sample, the pushover figure, `port_checks.json`, `gravity_sequence.json` |
| `tcl_check/` | The original files, their runs in OpenSees (Tcl), the same runs with the translation, and the comparison (`verify_tcl_runs.py`, `verify_tcl_runs.json`); see `tcl_check/README.md` |
| `cap_at_published_period.py` | The paper's 44 collapse intensities expressed as Sa at the published period of 1.51 s (needs the record files); result in `results/cap_at_published_period.json` |
| `ida_gravity_twice.py` | Collapse search of the 44 far-field components with the gravity sequence of the original file, each from its result with the loads once; resumable (needs the record files); result in `results/ida_gravity_twice.json` |

Run, for example: `python check_static.py smf4b_model smf4cg_model`, `python check_modeshape.py`,
`python run_record.py smf4b_model <file.AT2> 1.0 1.5`.
To regenerate a model file: `python -I port_smf.py <path>/SMF4B.tcl smf4b_model.py SMF4B`.

## Checks

### Against the original file itself (exact)

| Quantity | Port | Original file | Result |
|---|---|---|---|
| Commands of each type (nodes, elements, springs, constraints, masses, loads) | 130 / 74 / 56+16+14+16 / 22 / 24 / 28 | same counts | match |
| Mass | 7.2648 kip·s²/in | "7.265" printed by the file | match |
| Gravity load | 3,236.45 kip; support reactions sum to 3,236.45 | "3236.450" printed by the file | match |
| First-mode shape at the four floors, mass-normalised, before gravity | 0.13418, 0.28636, 0.42889, 0.52567 | 0.13418, 0.28636, 0.42889, 0.52567 (the lateral load vector stored in `SMF4B.tcl`) | identical to five digits |

The last row is the strongest check available without Tcl: the load vector in the original file is the authors'
own first-mode shape, and the port reproduces it. A mode shape does not change if all stiffnesses are scaled by
one factor, so this row does not by itself confirm the period.

### Against published values (approximate)

Published values are from Table 1 of Elkady and Lignos, "Seismic design criteria for steel moment resisting frames
for collapse risk mitigation", STESSA 2015. B = bare, C = composite beams,
BG = bare with gravity framing, CG = composite with gravity framing. The values of the two journal papers (Elkady and
Lignos 2014, 2015) are compared in finding 9 and in the table of checks among the supplementary tables of the paper.

| Model version | T1 port (s) | T1 published (s) | Difference |
|---|---|---|---|
| `smf4b_I10` (beam stiffness factor 1.0) | 1.548 | B: 1.51 | +2.5% |
| `smf4b` as distributed (factor 1.4, bare strength) | 1.432 | between B 1.51 and C 1.37 | – |
| `smf4cg_I10` (factor 1.0) | 1.401 | BG: 1.38 | +1.5% |
| `smf4cg` as distributed | 1.310 | CG: 1.25 | +4.8% |

Higher modes of `smf4b` as distributed: 0.449, 0.234, 0.137 s. After gravity (P-Delta): T1 = 1.468 s.

| Pushover (first-mode load pattern of the file) | Peak base shear | Roof drift at peak | 80% of peak (descending) | Zero base shear | Overstrength, port | Overstrength, published |
|---|---|---|---|---|---|---|
| `smf4b` as distributed | 431.9 kip = 0.154 W | 2.2% | 4.0% | 8.3% | 1.70–1.96 | B: 1.75 |
| `smf4cg` as distributed | 688.4 kip = 0.245 W | 2.5% | 4.5% | 10.0% | 2.70–3.12 | CG: 2.95 |
| `smf4b_col2` (variant) | 427.6 kip = 0.152 W | 1.2% | 3.5% | 7.3% | 1.68–1.94 | – |
| `smf4b_I10` (variant) | 428.6 kip = 0.153 W | 2.4% | 4.1% | 8.3% | 1.68–1.94 | – |

W = 2,805 kip (model mass × g). The overstrength range reflects an assumption of this check: the design base shear is
taken as Cs·W with Cs = 0.0787 (ASCE 7-10, SDS = 1.0 g, SD1 = 0.6 g, R = 8, T = CuTa = 0.95 s) and W either
2,805 kip or the 3,236 kip that the file labels "seismic weight". The design base shear of the published study was not used.
Ratio CG/B of peak strength: 1.59 in the port, 1.69 from the published overstrengths.

Hand check of the bare frame: a global sway mechanism with all hinges at their yield moments gives 495 kip
(544 kip with all hinges at capping); P-Delta takes about 59 kip at 2.2% drift, leaving 436–485 kip. The pushover
peak is 432 kip.

### Dynamic behaviour (plausibility only)

Settings as in the original: 2% Rayleigh damping at modes 1 and 3, Newmark average acceleration, analysis step
half the record step, collapse when any story drift exceeds 15%.

| Run | Result |
|---|---|
| Northridge, Rinaldi 228 (RSN 1063), bare frame | ×1.0: peak story drift 4.1%, residual 1.4%. ×1.5: collapse (stories 1–3) |
| Same record, composite frame with gravity framing | ×1.5: 7.3%. ×2.0: 13.2% with 12.7% residual, not counted as collapse by the 15% rule. ×2.5: collapse |
| Imperial Valley, Delta 262 (RSN 169), bare frame | ×1: 1.1%, ×2: 1.8%, ×3: 4.4%, ×4: 4.1%; no collapse |
| Collapse sample: 10 FEMA P695 far-field records (one component each), bare frame, Sa(T1) in steps of 0.2 g, bracket halved once | Collapse Sa(T1) from 0.55 to 2.15 g; median 1.0 g; log standard deviation 0.47. 71 runs, none with a convergence failure |

Ten records are too few for a fragility; the sample shows that the model collapses and that the solver is stable.

Cost on two processors: about 2 ms per analysis step; 12 s for a 20 s record, 40 s for a 100 s
record; the 71-run sample took 29 processor-minutes.

### Against runs of the original file in OpenSees 3.8.0 (Tcl)

O. F. Nemutlu ran four check files in OpenSees 3.8.0 (Tcl, macOS on ARM) on 25 November 2026: a first-mode pushover and the
record `NR94cnp.txt` of the original repository, each with the analysis sequence of the file and with the gravity loads
applied once. `tcl_check/verify_tcl_runs.py` compared the recorder files of these runs with the output of the port for the
same four runs. Its stored output is `tcl_check/verify_tcl_runs.json`; `../paper_tables_smf.py` reads it for the table of
checks among the supplementary tables of the paper (Table R20 of the technical report) and stops if the agreement is lost.
The recorder files of both sets of runs are in `tcl_check/original_files_and_runs.zip`.

| Quantity | OpenSees 3.8.0, Tcl | Port |
|---|---|---|
| Periods before gravity (the file prints three decimals) | 1.432, 0.449, 0.234, 0.137 s | the same |
| File as distributed: pseudo-time over the ten gravity steps; sum of vertical reactions | 1.1 to 2.0; 6,472.91 kip | the same |
| With `loadConst -time 0.0` after the static step | 0.1 to 1.0; 3,236.45 kip | the same |
| Pushover, peak base shear: as distributed; loads once | 392.12; 431.88 kip | the same; largest difference along the curve 0.003% of the peak |
| Record `NR94cnp.txt`, unscaled: peak story drift ratios | 3.43, 3.91, 3.43, 1.80% as distributed; 1.91, 2.15, 1.88, 1.12% with the loads once | the same; largest difference over time 0.0005% of the peak |

Limits: one pushover and one record for each sequence, on one build. The incremental dynamic analyses and the analyses
with recorded motions use the port's own driver and were not repeated in Tcl.

## Use in the paper

| Analysis | What was run | Outcome | Where |
|---|---|---|---|
| Collapse | Incremental dynamic analysis of `smf4b_model` with the 44 horizontal components of the 22 FEMA P695 far-field recordings; analysis step half the record step; 5 s of free vibration; collapse at 15% story drift; brackets to 3% | 330 analyses, 2.3 processor-hours; 2 needed a repeated step, none failed to converge; collapse Sa(T1) from 0.47 to 2.71 g, geometric mean 1.05 g | `ida_capacity.py`; `../../results/ida_p695_smf4b.json`, `../../results/collapse_records.csv` |
| Demands | A random sample of 500 of the 1,160 recordings that qualify (M >= 5.5, Rjb <= 80 km, lowest usable frequency <= 1/(2 T1)), one random horizontal component each, as recorded; analysis step at most 0.005 s | 500 analyses, 3.6 processor-hours; 2 collapses, 0 not converged, 0 with a repeated step; 498 used in the regressions | `../make_catalog_smf.py`; `../catalog_smf.npz`, `../../results/frame_suite.csv` |
| Statistics, tables, figure | Dispersions, optimal composites, collapse criterion, bootstrap and left-out tests | `../../results/results_smf.json` | `../paper_results_smf.py`, `../collapse_cim.py`, `../paper_tables_smf.py`, `../paper_figs_smf.py`; all four are run by `../../build_smf.sh` |

Time-step check for the demand runs (7 records, record step of at most 0.005 s against half of it): peak story drift,
peak floor acceleration and input-energy equivalent velocity differ by at most 0.23%, 0.42% and 0.05%.

## Findings about the original files

1. **The "bare" file is not fully bare.** `SMF4B.tcl` multiplies the beam moment of inertia by `Comp_I = 1.4`
   (the composite-slab factor) while the hinge strengths are those of bare beams. All ten files in the repository
   set `Comp_I = 1.4`. With the factor at 1.0 the period is 1.548 s, 2.5% above the published bare-frame value.
2. **Column hinges use the beam equations.** Every column spring is created with connection type 0
   (reduced beam section) rather than type 2 (column section), in all ten files. The gravity axial-load ratio that
   the files pass is therefore unused, and the columns keep more strength after capping than the column equations
   give (first-story post-capping rotation 0.24 instead of 0.11–0.12; capping-to-yield ratio 1.10 instead of 1.01).
   `smf4b_col2_model.py` shows the effect on the pushover.
3. **Version drift.** The hinge material (`IMKBilin`) in OpenSees 3.8.0 is the November 2022 implementation, and
   the panel-zone procedure in the repository cites a panel-zone model proposed in 2020, after the 2014–2015 papers.
   This is the likely reason for the 2–5% longer periods and the roughly 10% differences in strength, but that is
   an inference and was not verified.
4. The collapse limit in the original call is a story drift of 15%.
5. `SMF4CG.tcl` stores the same lateral load vector as `SMF4B.tcl`, so the mode-shape check is not available for it.
6. Two latent defects that do not affect these models: `Spring_Pinching` with response type 0 calls a procedure that
   the files do not define, and in `Spring_IMK` the factor `(9/8)` for columns with axial-load ratio above 0.2 is
   evaluated by Tcl as 1.

7. **Run as distributed, the file applies the gravity loads twice.** After the eigenvalue analysis the file runs
   one static step with `integrator LoadControl 1` (it makes the recorders write the mode shapes). That step leaves the
   pseudo-time at 1.0. The gravity pattern is `Linear` and is then applied in 10 steps of 0.1, so the load factor ends
   at 2.0. With the translated model taken through that sequence in OpenSeesPy 3.8.0, the vertical reactions sum to
   6,472.9 kip against 3,236.45 kip for the loads written in the file. **The drivers here (`smf_run.py`) apply the loads
   once, and every result of the paper is for that loading.** Effect of the doubled load on the translated model
   (`gravity_sequence.py`, `results/gravity_sequence.json`; the technical report reads its numbers from that file):

   | Quantity | Loads applied once (the paper) | Sequence of the file (loads twice) |
   |---|---|---|
   | First period after gravity | 1.468 s | 1.507 s |
   | Pushover: peak base shear; roof drift at the peak | 431.9 kip; 2.2% | 392.1 kip; 1.2% |
   | Pushover: roof drift at the first output point below 80% of the peak; at zero base shear | 4.0%; 8.3% | 2.9%; 5.6% |
   | Record `NR94cnp.txt` at scale 1.0: peak story drift ratio, stories 1 to 4 | 1.9, 2.1, 1.9, 1.1% | 3.4, 3.9, 3.4, 1.8% |
   | Same: story drift ratio left after 10 s of free vibration, stories 1 to 4 | 0.37, 0.24, 0.20, 0.00% | 3.18, 3.56, 3.06, 1.43% |

   The comparison script of the check package reads the recorder files, which hold every analysis step, and places
   the 80% point of the run with the loads applied once at 3.94%; the curve stored here keeps every twentieth step and
   gives 3.95%, which prints as 4.0%.
   This was established with the translation and then confirmed by the runs in OpenSees (Tcl) described above, in which
   the reactions of the file as distributed sum to 6,472.91 kip.

   **What the loads of the file are.** Floor by floor, the loads written in the file are
   reproduced by 1.05 times the weight of the floor's mass plus 0.25 times a live load of 50 psf (20 psf at the
   roof) on 7,000 ft2, half of the 140 ft by 100 ft plan:

   | Level | Weight of the mass (kip) | Gravity load in the file (kip) | 1.05 x weight + 0.25 x live load (kip) | Difference (kip) |
   |---|---|---|---|---|
   | Floor 2 | 719.96 | 837.20 | 843.46 | 6.26 |
   | Floor 3 | 708.03 | 830.90 | 830.93 | 0.03 |
   | Floor 4 | 708.03 | 830.90 | 830.93 | 0.03 |
   | Roof | 668.92 | 737.45 | 737.36 | -0.09 |
   | Sum | 2,804.94 | 3,236.45 | 3,242.69 | 6.23 (0.2%) |

   This is the combination 1.05D + 0.25L that FEMA P695 gives for nonlinear analysis (Section 6.1, Equation 6-1). Applied once, the loads are 1.15 times the seismic weight; with
   the sequence of the file they would be 2.31 times it (2.1D + 0.5L). The file states neither the live loads nor the
   area: they are the values that reproduce its numbers. `port_summary.py` stores the loads by floor (`floor_gravity`
   in `results/port_checks.json`) and `../paper_tables_smf.py` makes this check each time the tables are written.

8. **To run in OpenSees 3.8.0 (Tcl) the files needed two additions** (observed by O. F. Nemutlu on 25 November 2026
   with the build for macOS). `Generate_lognrmrand.tcl` requires the package
   `math::statistics` of tcllib, which the OpenSees build for macOS did not include; `mathstat_yerine.tcl` defines
   `math::statistics::random-normal` with the Box-Muller formula. And the inline series of the ground-motion pattern in
   line 548 of `SMF4B.tcl` (`Series -dt ... -filePath ... -factor ...`) was rejected with the error "tag is not
   specified"; `series_yerine.tcl` wraps the `pattern` command so that it becomes `timeSeries Path 9999 ...` with the same
   arguments. Both files are in `tcl_check/original_files_and_runs.zip` (`runs_opensees_tcl/additions_for_opensees_3.8.0_macos/`). Neither changes the model: all the standard deviations set in lines 104 to 109 of `SMF4B.tcl` are 1e-9.
9. **The published collapse capacity corresponds to the gravity loads applied once.** Elkady and Lignos (2014, Table IV;
   2015, Table IV) give a median of 1.03 g and a dispersion of 0.45 for the bare four-story frame and the 44
   far-field components, in terms of Sa at their period of 1.51 s. The paper's collapse intensities, expressed at 1.51 s
   (`cap_at_published_period.py`), have a median of 1.00 g and a dispersion of 0.40. With the gravity sequence of the
   file (`ida_gravity_twice.py`: all 44 components, each searched from its result with the loads once to a bracket of
   6%, 191 analyses) the collapse intensity of a component is 0.32 to 0.82 times its value with the loads
   once (median ratio 0.67) and the median at 1.51 s is 0.64 g. Stored: `results/cap_at_published_period.json`,
   `results/ida_gravity_twice.json`.

## Licence

GNU General Public License, version 3, as the original files (`LICENSE` at the top of the archive).
