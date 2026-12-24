# India gate v2: every rule, where it is enforced, which test covers it

`adj` = `tools/india_gate/adjudicate.py`, `score` = `tools/india_gate/score.py`. Tests are in
`tests/tools/test_india_gate_score.py` unless marked `gate:` (`test_india_gate.py`).
"Procedure" means code cannot check it.

## Inputs and locks

| Rule | Enforced | Test |
|---|---|---|
| Sealed gate unchanged; coordinate files have the pinned SHA-256 | `score.check_code` | run on the real repo files; stubbed in unit tests |
| Scoring code unchanged since 610b103 | `score.check_code` | same |
| Build record has the pinned SHA-256; 280 centres, 253 ok | `adj.build_record` | used by every cohort test; checked once against the real record |
| Chip files match the build record | `score.load_pixels` | `test_probe_and_chip_faults_do_not_use_the_attempt` |
| Checkpoint has the pinned SHA-256 | `score.Predictor` | loaded once on a made-up chip |
| Exact header; assigned IDs once each; 1/0/?; flag 1/0 | `sheet.validate` | gate: `test_validate_*` |
| Excluded row: presence and dominant blank | `sheet.validate` | gate: `test_excluded_class_cells_must_be_blank` |
| Excluded row has a note; no-image chip is excluded; dominant is blank or a class marked 1 | `adj.check_sheet` | `test_lock_validation` |
| Both originals hashed and locked; unchanged afterwards | `adj.lock`, `adj.load_v1` | `test_both_label_hashes_are_required_and_checked`, `test_locks_the_files_the_labelling_page_writes` |
| Raters independent, blind to model, maps, priors; no AI interpretation | Procedure; see PROTOCOL-DEVIATIONS.md | none |

## Agreement and adjudication

| Rule | Enforced | Test |
|---|---|---|
| Kappa per class on paired known values; rows flagged by either rater removed; "?" pairs skipped | `agree.agreement` | gate: `test_agreement_pairs_by_id_and_omits_unknowns_and_flags` |
| Report kappa, paired n, each rater's positives and negatives, dominant agreement | `agree.agreement` | same |
| 5 positives and 5 negatives per rater, else INCONCLUSIVE (reliability) | `agree.agreement`, `score.run` | `test_agreement_thresholds`, `test_unreliable_labelling_stops_before_scoring` |
| Adjudicate iff original kappa below 0.60 (0.60 does not) | `agree.agreement` | `test_agreement_thresholds` |
| Only disagreed known pairs; no hint of either answer | `adj.write_adjudication_sheet` | `test_adjudication_sheet_lists_only_disagreements_with_no_hint` |
| Log has reviewed IDs, agreed labels, a clarification per class | `adj.check_final` | `test_adjudication_must_be_complete_before_any_score` |
| Sam applies it to all usable chips | Procedure plus his `yes` | same |
| Agreed calls retained; other classes and flags fixed; inconsistent dominant cleared | `adj.check_final`, `adj.apply_agreed` | `test_apply_clears_dominant_and_v2_changes_are_limited` |
| v2 stored beside v1, never over it; hashed before the model runs | `adj.table`, `adj.lock_final`, `adj.load_final` | `test_adjudication_must_be_complete_before_any_score` |
| No class triggered: use v1 | `adj.load_final` | `test_no_adjudication_refuses_stray_v2_files` |
| Changed Sam labels counted per class, v1 against v2 | `score.run` | `test_apply_clears_dominant_and_v2_changes_are_limited` |

## Cohort, metrics, verdict

| Rule | Enforced | Test |
|---|---|---|
| Exclusion by either rater, or no image, removes the chip | `score.cohort` | `test_region_floor_30_passes_and_29_is_inconclusive` |
| 30 unexcluded chips in each of 7 regions | `score.run` | same |
| 10 positives and 10 negatives per class, else the whole gate is INCONCLUSIVE | `score.run` | `test_class_support_10_scores_and_9_stops_the_whole_gate` |
| Scores are `LandcoverTool.run` s2 raw values; one run per included chip | `score.Predictor`, `score.run` | `test_pass_report_and_single_attempt` |
| Missing output invalidates the run | `score.check_scores`, `score.run` | `test_missing_or_broken_output_invalidates_the_run` |
| Raw predictions saved; metrics computed from the saved file | `score.run` | `test_pass_report_and_single_attempt` |
| Non-interpolated AP per class on known rows; unweighted mean of five | `score.score_metrics` | `test_pass_report_and_single_attempt`, `test_fail` |
| Baseline is prevalence, recomputed within each draw | `score.average_precisions` | `test_fail[constant]` (delta interval exactly 0) |
| 7 whole regions, 2,000 paired draws, `default_rng(17)`, drop undefined draws, 95% percentiles | `score.bootstrap` | `test_inconclusive_when_too_few_draws_are_defined` |
| Fewer than 1,900 defined draws: INCONCLUSIVE; else PASS iff lower bound above 0, FAIL otherwise | `score.verdict` | `test_verdict_thresholds` |
| Regional AP only with both outcomes and 10 positives | `score.score_metrics` | `test_regional_ap_needs_both_outcomes_and_ten_positives` |
| WorldCover nearest neighbour; 5% presence; coverage, agreement, kappa, AP; 0.65 and 0.576 lines | `score.chip_grid`, `score.worldcover_counts`, `score.worldcover_report` | `test_chip_grid_matches_the_live_window`, `test_worldcover_counts_on_a_made_up_tile`, `test_worldcover_presence_is_five_percent` |
| Report: verdict or reason, commits, hashes, flow by region, dates and item IDs, counts, agreement, adjudication, AP, priors, intervals; aggregates only | `score.run`, `score.publish` | `test_pass_report_and_single_attempt` |
| Scored once; a failed run is reported with partial counts | `score.run` | `test_crash_after_the_attempt_uses_it_up`, `test_a_leftover_output_stops_before_the_attempt`, `test_pass_report_and_single_attempt`, `test_the_real_cohort_cannot_be_redirected` |
| No rule, model, threshold, seed or cohort change after viewing | Procedure; pins above | none |

No Kaggle notebook: the gate pins a local checkpoint path and the shipped `LandcoverTool.run`, so the run is local.
