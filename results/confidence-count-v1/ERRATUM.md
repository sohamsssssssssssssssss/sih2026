# CONFIDENCE-COUNT-V1 erratum (9 Dec 2026)

`results.json`, `REPORT.md`, `selection.json` and `ANALYSIS.md` are unchanged. This file records a bug in the runner and what it did and did not affect.

## The bug
`read_scored` in `eval/confidence_count.py` (commit 62dc08e) looked scored records up by `image_id`. The val list has 57 images that appear twice with different classes (115 rows). For those, the later record was used for both rows, so **58 val rows were paired with another row's reply and score**.

## Effect
| | Frozen fit (used, shipped) | Correctly paired fit (not used) |
| --- | --- | --- |
| Platt coefficient / intercept | 3.78 / 2.12 | 4.43 / 2.52 |
| Threshold | 0.814 | 0.696 |
| Val coverage / answered accuracy | 78.7% / 90.1% (mis-paired) | 85.7% / 90.1% |

- **Test results are unaffected.** The 1,000 test image ids are unique, so the test scores and answers were paired correctly. Re-running the evaluation with the fixed reader on the same frozen selection reproduces the committed test metrics, intervals and gate result exactly.
- **The frozen rule stays the shipped rule.** It is the rule that was evaluated once on test (answered accuracy 0.949, coverage 0.663). Applied to the correctly paired val rows it answers 78.7% at 93.6% accuracy, above the 0.90 target.
- No refit and no new gate. The calibrated probability still failed its gate and is not shown.

## Fix
`read_scored` now pairs records with rows by position and checks the row id (image_id, plus the prompt when the record has one); the scorer now writes the prompt. `eval/test_confidence_count.py` covers repeated image ids, wrong order and wrong length. Because the file changed, its hash no longer equals `code_sha256` in `results.json`; commit 62dc08e is the code that produced the results.
