# Counting V2-Mac preregistration

This gate evaluates the exact offline Mac counting model on DIOR test. The previous Mac-to-Kaggle parity decision remains **FAIL**. On 200 paired rows, verbatim agreement was 85.0% and the absolute exact-accuracy gap was 4.0 percentage points. [Mac parity report](../../results/mac-adapter-parity/REPORT.md)

## Model and frozen data

Use the app's `SharedQwenMPS` provider on Apple Silicon, with the pinned Qwen2.5-VL-3B-Instruct base at revision `66285546d2b821cf421d4f5eb2576359d3770cd3` in FP16 (torch.float16), SDPA attention and the MPS device. Run offline with CPU fallback disabled, and load the sealed Counting V2 LoRA through the serving runtime. The receipt SHA-256 is `6714e0ba41d6474604f35bd31ab8142e8afddc5976f8896a9e23da17bdfcd3b1` and the weight SHA-256 is `d43e6bab402bb521385b5318308a8f507988f858ce7d2e96829360ce3681a579`. Use the package versions recorded by the Mac parity run. There is no retraining, tuning, candidate selection or change to the serving prompt.

Use the same frozen 1,000 V2 eval rows, 500 present and 500 absent. Verify the manifest SHA-256 `8770896c20454ea704a66de4d285bcc4e7e9509cd415ac30dc554002041f79c2` and the row inventory and hash against it. Verify `~/Datasets/DIOR-VOC/DIOR-VOC-pinned.zip` is 7,423,852,627 bytes and has SHA-256 `7a386a56ba815333627d89d3b8b372d1af2a07b78955c017530ec62b7f1e0540` before extracting the required JPEGs outside the checkout. The rows were used for Kaggle V2 and 200 of them were used for Mac parity. Reuse is acceptable for this fixed candidate because no rows or settings are selected or tuned from those results. The evaluation is a single-seed DIOR test result with prior exposure to the sample.

## Protocol and decision

Inherit the [frozen Counting V2 gate](https://github.com/sohamsssssssssssssssss/sih2026/blob/12d2a7c17d40d40076dfc450f1886ba708db5a14/docs/gates/COUNTING-V2.md) and the [original scoring implementation](https://github.com/sohamsssssssssssssssss/sih2026/blob/3d0d9947ecdba9678a6829bd1783bc5f32f3d0fa/tools/score_counting_v1.py). Use the exact frozen prompt, greedy decoding with at most eight new tokens and the V2 parser. A reply must be a single unsigned integer with optional surrounding whitespace. Predictions above 999 are malformed, count as misses and incur an absolute error penalty of `max(true, 10)`.

Run every arm on the Mac on the same rows. The Qwen arms are adapter on the real image, adapter with the frozen deterministic shuffled class, adapter on a same-size RGB (128, 128, 128) image and base Qwen with the adapter disabled. Always-0 is computed locally. Run the same Grounding DINO Swin-T OGC detector in FP32 on the Mac CPU using its native CPU implementation, the original detector and BERT pins and GroundingDINO 0.4.0. Preserve the original transforms, text threshold 0.25, strict box threshold 0.35, box clipping and greedy NMS at IoU 0.5. Base Qwen is informational. An incomplete arm means the gate is unscored and the Mac config remains unavailable live.

Retain every row in the registered denominators. Report exact accuracy, MAE, within ±1, malformed rate, presence accuracy and exact accuracy given presence, overall and by gold-present and gold-absent split. Report the real adapter's deltas with two-sided 95% linear percentile intervals from the paired 10,000-draw image bootstrap using NumPy `default_rng(17)`.

PASS requires all four checks:

1. Real adapter exact accuracy exceeds always-0, with paired 95% lower bound strictly above zero.
2. Real adapter MAE is below always-0, with paired 95% upper bound of adapter minus always-0 strictly below zero.
3. Real adapter exact accuracy exceeds DINO @0.35, with paired 95% lower bound strictly above zero.
4. Real adapter exact accuracy strictly exceeds each control on the point estimate. Report both intervals.

Publish aggregate scores, timing, artifact hashes and the verdict only. A PASS approves the matching Mac configuration as its own DIOR-tested model. The Kaggle result and the separate parity failure remain on record. A FAIL leaves live Mac counting unavailable.
