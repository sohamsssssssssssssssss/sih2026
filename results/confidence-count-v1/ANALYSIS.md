# CONFIDENCE-COUNT-V1 analysis (DIOR, not India)

Gate: [docs/gates/CONFIDENCE-COUNT-V1.md](../../docs/gates/CONFIDENCE-COUNT-V1.md) (65e6644). Runner: `eval/confidence_count.py` at 62dc08e. Selection record committed before the test run: df13c3c. The test rows were scored and evaluated once. Outcome: **FAIL**. Conditions (a) and (b) failed; (c) and (d) passed. Under the gate's fallback rule, **abstention may ship without a probability; the calibrated probability does not ship.**

## What was run

- Val: the 1,000-row DIOR val list (942 images), Platt fitted on log-score: confidence = sigmoid(3.781 · log(score) + 2.119). Abstention threshold 0.814 (val: 78.7% answered, 90.1% of those correct). Val scoring took 1,541 s.
- Test: the 1,000 frozen V2 rows. **Determinism check passed by hash:** the re-run's prediction file has SHA-256 `b32d2ad0…`, identical to the V2-Mac run. The scoring path was also checked against the plain live predict path on the first 50 val rows (identical replies). Test scoring took 1,456 s.
- ECE bins: confidence sorted by (confidence, row id), stably, then split into 15 equal-count chunks. This is how ties are broken, and the clarification was added after the gate was written; it changes no rule.

## Results (test, 1,000 rows; 95% intervals are bootstrap over images)

| Rows | n | ECE | Coverage | Answered accuracy |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1000 | 0.090 [0.078, 0.112] | 0.663 [0.634, 0.690] | 0.949 [0.932, 0.965] |
| Present | 500 | 0.113 [0.094, 0.156] | 0.436 [0.391, 0.480] | 0.876 [0.833, 0.918] |
| Absent | 500 | 0.105 [0.093, 0.121] | 0.890 [0.863, 0.915] | 0.984 [0.972, 0.995] |

- (a) overall ECE 0.090 against a limit of 0.05, CI upper bound 0.112 against 0.08: **fail**.
- (b) present-row ECE 0.113 against 0.08: **fail**.
- (c) answered accuracy 0.949 (limit 0.87), CI lower bound 0.932 (limit 0.84): pass.
- (d) coverage 0.663 against 0.30: pass.
- (e) Present rows: coverage 0.436, answered accuracy 0.876. The tool does not mostly abstain on present objects (coverage is well above 0.10).

## What the numbers say

- **Abstention works.** Replies below the threshold are withheld, and the 66% that are answered are right 95% of the time (overall exact accuracy of all rows is 75.2%). On present rows, the answered 44% are 88% correct against 54% for all present rows. This is the useful result.
- **The probability is not calibrated.** This is not carried by the absent rows: both subsets fail ECE (present 0.113, absent 0.105). Mean confidence is 0.74 against 0.75 accuracy overall, so the failure is in the shape, not the average.
- **Why, by inspection of the reliability bins (an observation after the run, not a refit):** the Platt form `sigmoid(a·log(score) + b)` cannot exceed `sigmoid(b)` = 0.893, because log(score) is at most 0. The nine highest-score bins on absent rows and the top bins overall all sit at confidence 0.89 while their accuracy is 0.97 to 1.00, so the probability is systematically under-confident at the top. Present rows are over-confident in the middle (for example confidence 0.64 to 0.78 with accuracy 0.33 to 0.48), and under-confident at the top.
- The fit is not rerun or adjusted: gates and results do not change after a run. A different calibration form would need its own pre-registered gate.
- Val and test differ: val accuracy 79.0% against test 75.2%; the answered-set accuracy was 90.1% on val (the target) and 94.9% on test, so the threshold was conservative on test.

## Caveats

1. DIOR only, not India; one model and one configuration (V2-Mac on MPS).
2. Scores come from a generative model's token probabilities.
3. One calibration set of 1,000 rows (942 images); the intervals cover test-image sampling only.
4. Absent rows are about 96% correct, so a confidence that mostly separates absent from present would look good overall; here both subsets fail anyway.
5. The abstention rule's test accuracy (94.9%) is higher than its val target (90%). Do not read it as a guarantee of that level on other data.

## Not claimed

A calibrated probability for the counting tool, India performance, that the confidence is in the app (nothing is wired), or any coverage and accuracy figure outside DIOR.
