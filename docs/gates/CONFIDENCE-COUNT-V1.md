# CONFIDENCE-COUNT-V1 preregistration: calibrated confidence and abstention for the counting tool

Registered 9 Dec 2026, before any scoring run. This gate and its thresholds do not change after a run. Docs only: nothing in this commit loads a model or scores a row.

## 1. Claim tested

The counting tool's confidence is calibrated on held-out DIOR images, and a pre-set abstention rule makes the answered counts reliable. **DIOR domain only.** Not validated on India. Every result title and caption must contain the words "DIOR (not India)".

## Tool and data

- **Tool:** the live V2-Mac counting configuration (`qwen-counting-v2`): pinned Qwen2.5-VL-3B-Instruct with the sealed Counting V2 LoRA on Apple MPS, FP16, SDPA, greedy decoding. Adapter weight SHA-256 `d43e6bab402bb521385b5318308a8f507988f858ce7d2e96829360ce3681a579`, receipt `6714e0ba41d6474604f35bd31ab8142e8afddc5976f8896a9e23da17bdfcd3b1`. Its gate result is `results/counting/v2-mac/` (exact 75.2% on the frozen test; about 96% on absent rows and 54% on present rows; 1.3% malformed overall, 2.6% on present rows).
- **Test set:** the frozen V2 eval rows, 1,000 rows on 1,000 distinct DIOR test images (500 present, 500 absent), manifest SHA-256 `8770896c20454ea704a66de4d285bcc4e7e9509cd415ac30dc554002041f79c2`, rows hash `88f5ca233678bc638d29afc2d8b2e1caacc2bbfb0b9f3f6f1ea578b4b6028ffe`. Test labels are never used before section 7.
- **Calibration set (val):** `~/Datasets/DIOR-VOC/dior-count-val-seed17-1000.json`, 1,000 rows (500 present, 500 absent) on 942 distinct DIOR val images (ids 05865 to 11722). Checked before this gate: no image appears in the counting training rows (4,967 rows, ids up to 05862), the checkpoint-selection rows (500), the V1 eval rows (1,000) or the V2 test rows. The adapter was trained for one epoch and the final checkpoint kept, so this list was not used for training or checkpoint selection. It was used once before, to tune the Grounding DINO baseline thresholds, which does not touch the Qwen adapter. I read the training config and manifests, not the training pack itself (SHA-256 `f1d669bf…`).
- The 1,000 val rows cover 942 distinct images, so 58 rows are repeats of an image already in the list. The Platt fit and threshold use all 1,000 rows and do not need an image-level split. Test resampling is by image (section 8).

## 2. Score

For each row, run the live tool's path: same model, adapter, prompt (`prompt_for(category)`), image resize, `max_new_tokens`, `do_sample=False`, `num_beams=1`. The **raw score** is `exp(sum of the log-probabilities of the generated number tokens)` under that greedy decoding, from the first digit token to the last; any end-of-sequence token is excluded. A **malformed reply** (no parseable count) has score 0 and is counted as wrong everywhere.

## 3. Correct

A row is correct when the parsed count equals the ground-truth count.

## 4. Determinism check (before any calibration claim)

The per-row answers of the V2-Mac test run were not kept. The only stored per-row file (`~/Downloads/counting-v2-eval/adapter-real.jsonl`) is from the Kaggle run (73.5% exact, 5.2% malformed) and is **not** used. Instead, the re-run of the 1,000 test rows must either:

- reproduce the V2-Mac `adapter-real` prediction file hash `b32d2ad0…` (`results/counting/v2-mac/scores.json`) byte for byte, **or**, if the file layout differs from the gate-time runner,
- reproduce the V2-Mac aggregates exactly: 752 of 1,000 exact, 13 malformed, 272 of 500 present rows exact, 480 of 500 absent rows exact.

If neither holds, STOP before any calibration or abstention claim, and report. This replaces a row-level agreement rule that cannot be applied. Scores are computed in the same run as the answers. The test rows are scored for the determinism check, but no test label is used for fitting.

## 5. Calibration (fit on val only)

Platt scaling: logistic regression of correct (1) or wrong (0) on `log(raw score)`, fitted on the val rows with raw score > 0 (scikit-learn `LogisticRegression`, `C=1e6`, otherwise defaults). Raw scores are clipped below at 1e-12 before the log. The calibrated confidence is `sigmoid(a · log(score) + b)`. Malformed rows have confidence 0. The two coefficients are frozen and written to the selection record before any test row is scored for calibration.

## 6. Abstention (fit on val only)

Candidate thresholds are the distinct val confidence values. Choose the **lowest** threshold `t` such that, among val rows with confidence ≥ t and confidence > 0, accuracy is at least 0.90 **and** at least 50 val rows are answered. If no threshold qualifies, the tool never answers (coverage 0) and the gate fails (d). Below the threshold the tool replies "low confidence, count not given". `t` is frozen with the coefficients.

## 7. Evaluation (once)

Evaluate once on the 1,000 test rows with the frozen coefficients and threshold. Report, overall and separately for present rows (gold count above 0) and absent rows (gold count 0):

- **ECE** with 15 equal-mass bins: sort rows by confidence, split into 15 bins of near-equal size, ECE = sum over bins of (bin share) × |bin accuracy − bin mean confidence|. For the present and absent subsets, bins are formed inside the subset.
- The reliability diagram (bin mean confidence against bin accuracy).
- **Coverage:** the share of rows answered (confidence ≥ t and > 0).
- **Answered accuracy:** accuracy among answered rows.

## 8. Intervals

Bootstrap over test **images**: 1,000 resamples with replacement, seed 17, 95% percentile intervals, binning recomputed inside each resample. A resample with no answered row counts as answered accuracy 0. Intervals are reported for every metric above; the gated ones are named in section 9.

## 9. Pass rule (all four required)

- **(a)** Overall test ECE ≤ 0.05 and the upper bound of its 95% interval ≤ 0.08.
- **(b)** Present-row test ECE ≤ 0.08, so calibration is not carried by the absent rows.
- **(c)** Test answered accuracy ≥ 0.87 (within 3 points of the 0.90 target) and the lower bound of its 95% interval ≥ 0.84.
- **(d)** Test coverage ≥ 0.30.
- **(e)** Reported, not gated: answered accuracy and coverage on the present rows. If present-row coverage is below 0.10, the analysis must say that the tool mostly abstains on present objects.

## 10. If it fails

Confidence stays null and the results are reported. If only (a) and (b) pass, calibrated confidence may ship without abstention. If only (c) and (d) pass, abstention may ship without a probability. Nothing ships from this gate in any other combination. Nothing is wired into the app or router by this gate; any wiring is a later step.

## 11. Limitations, stated before the run

- DIOR only, not India.
- One model and one configuration (V2-Mac on MPS). The Kaggle configuration disagreed with the Mac one on 15% of rows in the parity test, so these results do not transfer to it.
- Calibration may mostly reflect present against absent: absent rows are about 96% correct and present rows about 54%, so a confidence that only separates the two can look good overall. Gate (b) and the report in (e) are there to expose that.
- The scores come from a generative model's token probabilities, which are not trained to be calibrated.
- The val rows include 58 repeat-image rows (942 distinct images), and the 10% malformed rate on the present rows is a large point mass at confidence 0.
- One calibration set of 1,000 rows; the intervals cover test-image sampling only, not the choice of calibration rows.
- The determinism check cannot compare rows (section 4).

## 12. Implementation and outputs (later, not now)

A standalone scoring runner outside the app, on the Mac with MPS, about 50 minutes for val plus test (about 1.5 s per row). Outputs go to `results/confidence-count-v1/` as aggregates only: the calibration coefficients, the threshold, ECE, coverage and accuracy with intervals (overall, present, absent), the reliability-diagram bins, the determinism-check result, the selection record, the config hash, the code commit and file hashes. Per-row scores and answers go to a gitignored private directory and are never committed.
