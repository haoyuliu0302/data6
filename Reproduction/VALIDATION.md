# Validation notes

## Source checks

The initial current-list scorer used serial positions. Its separate assertion of equality to the binary online archive flag failed. The archive includes later-list intrusions among the binary flags. Reconciliation against studied and reported word strings explained all 4,064 discrepant flags, including 3,015 in test lists. In a diagnostic replay the original rank construction and the revised one disagreed in zero slots on 42,426 lists. [Original local scorer](validation/paz_before_flag_check.py.txt), [line changes](validation/scorer.diff), [replay](validation/scorer_recheck.json). The independent original public records are distinct from this project's own scorer. The original screen was never reported as producing a successful match.

The source-only diagnostic rebuilt both similarity matrices, the common word projections, stimulus schedules, all individual position arrays, condition masks and interword timing proxies. The 1,638 stimulus words were all found among the USF cues. The original 400-dimensional matrix and rebuilt matrix agreed at every classification boundary. The 177-person source cohort is checked from exposure to all three early visits and at least one later visit, without using a participant's response preferences.

## Model checks

For one printed settings run the port with the matching random generator reproduced every output slot of the separately compiled Cython implementation. Other settings are precision sensitivities and not all reproduced bit for bit. The cross-fitted run uses a fixed seed scheme, response history carried over the original truncated schedule, actual short lists for scoring, and the original word2vec matrix. [Parameter lock](validation/REFIT_LOCK.json) applies to the initial calibration script, preserved in validation. The current script explicitly marks zero-denominator lag summaries unavailable, checks that all advancing vectors are finite, and saves the numerical block summaries. There were 41 unavailable screening scores among 2,304 evaluations. The screening and finalist tables and selected vectors agreed after those changes.

The accompanying estimates in the paper are conditional on the chosen parameters. Standard errors across repeated simulation draws describe computational precision. They are reported separately from participant sampling intervals. The reciprocal bounds are model diagnostics for state distributions shared across positions with a common gain cap. The source coefficients are not maximum-gain estimates. [Counterexamples](reference/mixture_witness.json) show other mechanisms can mimic the three-condition ordering on B.

## File boundaries and remaining limitations

Some source records were used earlier to develop hypotheses. The original dated records in validation and history distinguish new analysis questions from independent confirmation. Earlier score tables for the separate transfer test use supplied participant fits. Returning participants do not form an independent sample. Comparisons of order balance omit pairs seen in only one order. Unweighted counts in the corresponding terminal table are before weighting on this restricted support. Output rates with no variation are descriptive only. The formula for a conditional direction is undefined for some cells with no observations.

The source build and a default-input build are independent executions of the local analysis pipeline. They can expose a processing inconsistency and do not validate psychological interpretation or the original investigator's collection procedures. No response-latency measurement or outcomes from the follow-up stimulus plan have been added to the observations.
