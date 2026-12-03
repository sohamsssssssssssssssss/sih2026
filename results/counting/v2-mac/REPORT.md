# Counting V2-Mac

**PASS** on 1,000 frozen DIOR test rows. The [preregistration](../../../docs/gates/COUNTING-V2-MAC.md) was committed as `461d4879e698311071b6d55a9c5a0e214a3ba389` before the first inference. This gate evaluates the sealed adapter on FP16 Qwen with Apple MPS and SDPA. The [Kaggle V2 gate](../v2/REPORT.md) passed on its NF4 CUDA configuration. The [separate Mac parity check](../../mac-adapter-parity/REPORT.md) remains **FAIL**.

The 1,000 rows had already been used for the V2 gate, and 200 also entered the parity check. The model, rows, controls and decision rules were fixed. Claims are limited to this single-seed DIOR test sample.

## Four gate checks

Deltas are real adapter minus comparator. The intervals are the original paired 10,000-draw 95% bootstrap with seed 17. Check 4 uses both point estimates. Its intervals are reported for context.

| Check | Delta | 95% CI | Decision |
| --- | ---: | ---: | --- |
| 1. Exact vs always-0 | +25.20 pp | [+22.30, +28.10] pp | PASS |
| 2. MAE vs always-0 | -1.08 | [-1.43, -0.78] | PASS |
| 3. Exact vs DINO @0.35 | +43.40 pp | [+39.70, +47.00] pp | PASS |
| 4. Exact vs shuffled class | +26.30 pp | [+23.30, +29.30] pp | PASS |
| 4. Exact vs grey image | +25.20 pp | [+22.30, +28.10] pp | PASS |

## Present and absent

The cells show exact accuracy, MAE and malformed rate, in that order. Each split has 500 rows. Within-one, presence accuracy and exact accuracy given presence are recorded in [scores.json](scores.json).

| Mac arm | Overall | Present | Absent |
| --- | --- | --- | --- |
| adapter-real | 75.2% / 1.349 / 1.3% | 54.4% / 2.654 / 2.6% | 96.0% / 0.044 / 0.0% |
| adapter-shuffled | 48.9% / 2.673 / 1.0% | 9.6% / 4.840 / 1.0% | 88.2% / 0.506 / 1.0% |
| adapter-grey | 50.0% / 2.431 / 0.0% | 0.0% / 4.862 / 0.0% | 100.0% / 0.000 / 0.0% |
| base-qwen | 55.2% / 2.129 / 0.0% | 55.4% / 2.650 / 0.0% | 55.0% / 1.608 / 0.0% |
| dino-035 | 31.8% / 2.274 / 0.0% | 45.2% / 3.542 / 0.0% | 18.4% / 1.006 / 0.0% |
| always-0 | 50.0% / 2.431 / 0.0% | 0.0% / 4.862 / 0.0% | 100.0% / 0.000 / 0.0% |

On the same sample, Kaggle V2 got 95.4% exact on absent rows and 51.6% on present rows, versus base Qwen's 51.8% on present rows. On the Mac, absent exact accuracy was 96.0%, and present exact accuracy was 54.4% versus 55.4% from Mac base Qwen (-1.0 percentage points). This is a descriptive comparison on the reused sample.

## Runtime

The Qwen arms ran in a single offline FP16 MPS process on macOS 27.2.1 (arm64) with torch 2.15.0. The separate FP32 Grounding DINO arm ran on the same Mac's CPU. The always-0 arm was computed locally on the same row order. The aggregate scores record runtime versions and the verified artifact hashes.

| Arm | Seconds | Seconds per row |
| --- | ---: | ---: |
| adapter-real | 1399.2 | 1.399 |
| adapter-shuffled | 1409.2 | 1.409 |
| adapter-grey | 1436.6 | 1.437 |
| base-qwen | 1355.1 | 1.355 |
| dino-035, including CPU model load | 951.7 | 0.952 |

The Qwen and DINO stages took 109.8 minutes combined, including model loading and verified image extraction after the archive check.

The matching Mac configuration qualifies for live counting as its own validated model.
