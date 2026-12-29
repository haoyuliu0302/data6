# Reproducing the free-recall analyses

The primary inputs are compact numerical records derived from public behavioral archives. No original participant identifiers, typed response strings, contact fields, browser identifiers, EEG recordings or login data are needed for the standard run. The strings in the word arrays are the stimulus vocabulary. All estimation runs locally. No network calls, credentials or GPU are needed for the commands below.

## Running from this folder

Tests used Python 3.13.9 on Windows, the packages in [requirements.txt](requirements.txt), and a C++17 compiler called `g++` on PATH. Use a fresh environment if the packages are absent. The compiler is required for the complete model analysis. Python assertions must remain enabled.

```text
python -B run.py --verify
python -B run.py --quick
python -B run.py --full
```

- Verification reads the [integrity manifest](checksums.json) for bundled inputs, scripts, validation materials and reference outputs.
- Quick recomputes 25 main human and forecast files. It includes the actual four-outcome forecast and participant bootstrap, the unarranged-list tests, role and timing controls, overlap comparisons, algebraic checks and triplet reanalysis.
- Full additionally reruns the historical random-list prediction, the earlier transfer from PEERS 1 to PEERS 2, crossovers away from the first response, published-model simulations, sensitivity checks, two-fold re-estimation and all supplemental tables. The participant-specific coefficients for the historical PEERS transfer are archived inputs to this comparison. The new forecast and nine-parameter sensitivity are estimated by this package.
- Each invocation creates a new time-stamped folder in runs. Use `--out` with a path that does not exist to choose the destination. The code copies inputs before calculations. Logs by step and the final [summary format](../Checks/replay_raw.json) identify missing or changed outputs. Text files are checked bytewise first. The fallback for numerical CSV differences uses relative tolerance 1e-7 and absolute tolerance 1e-9. The fitted coefficients and the selected parameter vectors are checked separately. A different platform or generator can alter simulated results. The direct C-library draw comparison with the saved reference is Windows-specific.
- To regenerate the manuscript tables independently after a successful full run, use `python -B build_tables.py reference generated_tables`. No paper source is overwritten. Figure sources and portable input tables are in [the LaTeX folder](../LaTeX/figure_source/).

## Optional source-level rebuild

The local runner supports independently obtained copies of the 11 exact files in [sources.json](sources.json), with canonical names, source URLs and checksums. The full source archives are deliberately outside this working set. Some contain records irrelevant to the calculations. Use only authorized local copies and keep temporary work private. A ZIP file named as an input below is an original public source format.

```text
python -B run.py --full --raw D:/local/public_inputs
python -B run.py --full --raw D:/local/public_inputs --rebuild-cython
```

The second invocation also needs Cython 3.3.2, Python development headers and the local C compiler. It builds a reference from the checked source for comparison. The public code is attributed in the implementation and in [sources and adaptations](SOURCES.md). No Python object from the published parameter grid is unpickled. The grid is inspected as primitive data. The regular full analysis uses the saved reference arrays for the same-draw check.

The source build checks all regenerated stimulus, inclusion, timing, identity-map and position arrays against the supplied numerical inputs, recreates the original scoring discrepancy and verifies that the ranks did not change. It reconstructs 11,752 actual short-list schedules for comparison with CMR2, and leaves 24-word lists in their appropriate history or separate behavioral roles. It then runs the same analyses as the self-contained full build. The two source-only flow files are skipped if raw archives are absent.

## Reading the outputs

| Paper question | Scripts under scripts | Reference files under reference |
|---|---|---|
| Role of the adjacent word, actual first versus eventual B | move_design, threeway | move_profile.csv, threeway.csv, threeway_support.csv |
| Temporal grouping and competing options | paz_timing, competition, mirror | move_timing.csv, move_mh.csv, matrix_sensitivity.csv |
| Last-pair sequences and triplets | front_paths, end_start, triplet_prior | onsets.csv, end_delay.csv, triplet_prior.csv |
| Frozen role, calibrated target baseline | move_predict, reallocation | move_transfer.csv, move_parameters.csv, move_bounds.csv |
| Heterogeneous earlier-only rules | reciprocal, witness | reciprocal.csv, mixture_witness.json |
| Original noninitial test and transfer failures | b1_entry, b2_frozen, b3_instruction, check_instructions | random_behavior.csv, random_zero_*.csv, instruction_change.csv |
| Order reversal and timing | order_test, practice, placement | ord_*.csv, practice.csv, placement.csv |
| Context reconstruction | context_run, context_compare, context_position, move_cmr | calibration_*.csv, context_*.csv, move_cmr.csv |
| Semantic strength and initial competition | context_gain | semantic_gain.csv, move_gain.csv |
| Re-estimation on general recall statistics | recalibrate, recal_evaluate | recal_screens.csv, recal_finalists.csv, recal_evaluation.csv, recal_role.csv |

Letters refer to study positions, left to right at the end of the list. AB and BC have a single strong adjacent link. W has three weak links. The main denominator includes every eligible list. `unit=mean` means a single study estimate with the online design cells weighted equally. Percentages and percentage points in the paper are 100 times the underlying fractions. The forecast loss unit is bits per list. Positive advantage means lower loss for the within-pair rule. Some checks use broader last-pair samples without the restriction on the third position. Zero-information fits, goals without valid denominators and empty conditional cells are unavailable, distinct from zero effects.

The [history](history/) contains time-ordered research notes. Historical paths there refer to the development workspace, not to the required run location. The analysis was exploratory. An initial negative test is preserved. A source-parameter lock and earlier code versions record the order of work without implying public preregistration. See [validation notes](VALIDATION.md) for changes and the limits of reproducibility.
