# Counting v1 preregistration

Registered 1 Dec 2026, before any counting pack, training or evaluation run. Thresholds, metrics, parser and schema below do not change after a run without a CLARIFICATION or AMENDMENT file committed before that run. This gate does not promise a pass.

## Data

- Source: the original DIOR VOC mirror, https://zenodo.org/records/11213149/files/DIOR-VOC.zip, SHA-256 `7a386a56ba815333627d89d3b8b372d1af2a07b78955c017530ec62b7f1e0540`. Data are restricted. Only IDs and hashes are tracked; no images, annotations or derived labels go to tracked files or the public remote.
- Fresh splits, image-disjoint. Each split has one (image, class) pair per image, 1:1 present/absent, 50 per class where possible, seed 17, over the 20 DIOR classes.
  - Train: 5,000 pairs from DIOR train.
  - Select: 500 pairs from DIOR val. The images of the earlier 1,000-pair val sample (`feature/count-grounding` 1837259, `results/count-dior/dior-count-val-seed17-1000.json`) are excluded.
  - Eval: 1,000 pairs from DIOR test.
- Ground truth is the number of VOC boxes of that class in the image's annotation.
- Annotations whose recorded size is not 800 × 800 are dropped before sampling, as in the earlier DIOR count work, and the dropped count is recorded per split.
- Eval rows are frozen thereafter. The frozen manifest is [results/counting/MANIFEST.json](../../results/counting/MANIFEST.json); verify its input and split hashes before any run.

## Question, decoding and parser

- Prompt (user text, with the image): `How many {class} are in this image? Answer with one integer.`
- Greedy decoding, at most 8 new tokens.
- Registered parser: the reply must be a single non-negative integer only. Anything else is malformed, and malformed is wrong: it counts as a miss, and MAE uses the penalty `max(true, 10)` for that row. No extra or alternative parser.

## Candidates

- **PRIMARY:** Qwen2.5-VL-3B-Instruct (revision `66285546d2b821cf421d4f5eb2576359d3770cd3`) with a QLoRA r16 counting adapter trained on the train pairs, in the same config family as `kaggle/grounding_train_config.json` (rank 16, alpha 32, dropout 0.05, lr 1e-4, micro-batch 1, gradient accumulation 8, seed 17), 1 epoch.
- **INFORMATIONAL:** base Qwen2.5-VL-3B zero-shot with the same prompt, decoding and parser. Not part of the decision.
- No hybrid (detector plus VLM, presence gate, or similar) in this gate. Hybrids need a later AMENDMENT.

## Baselines (on the new eval)

- **Always-0:** predict 0 for every row.
- **Grounding DINO @0.35:** box threshold 0.35, text threshold 0.25, NMS IoU 0.5, as the app uses it; count = number of kept boxes. No tuning on eval.

## Controls (adapter)

- **Shuffled class:** the class word is taken from a different-parent eval row; the gold count is unchanged. Order eval rows by the SHA-256 of the UTF-8 string `17:shuffle:{image_id}` and give each row the class of the next row, wrapping at the end. Report the number of donors whose class matches the row's own class.
- **Grey image:** constant RGB (128, 128, 128) at the same dimensions, class and gold unchanged.

## Metrics

Exact accuracy, MAE, within ±1, malformed rate, presence accuracy (prediction > 0 versus gold > 0), and count-given-present exact (exact accuracy on gold > 0 rows). Each is reported overall and split into present and absent rows. All frozen rows stay in every denominator.

## Decision and uncertainty

Paired bootstrap: 10,000 draws with NumPy `default_rng(17)`, resampling eval images with replacement, using the same draws for every pair of conditions. Two-sided 95% intervals are the 2.5th and 97.5th percentiles with linear interpolation.

**Counting PASS** requires all of:

1. Adapter exact > always-0 exact, with paired 95% lower bound > 0.
2. Adapter MAE < always-0 MAE, with paired 95% upper bound of (adapter − always-0) < 0.
3. Adapter exact > Grounding DINO @0.35 exact, with paired 95% lower bound > 0.
4. Adapter exact with real inputs > adapter exact under each control (shuffled class, grey image); point and interval reported.

Point ties or bounds at zero are not passes.

## Claims

- No claim about Cartosat or RISAT, and none about the resolution gate (not tested).
- Single seed, DIOR test only.
- On FAIL, record the failure and keep counting as `experimental_unvalidated`.

## Compute note

The grounding adapter trained 1,250 optimizer steps × 8 microbatches = 10,000 microbatches in 7.1 T4 hours (about 2.6 s per microbatch). Counting is 5,000 pairs, 1 epoch = 625 steps × 8 = 5,000 microbatches, so about 3.6 h; with setup and checkpoint I/O, budget **3.5–4.5 T4 hours for training**. Eval is 4,000 Qwen decodes (adapter eval, shuffled, grey, base) at ≤ 8 tokens, at 1–2 s each 1.1–2.2 h, plus 1,000 DINO passes at 0.2–0.6 s (≤ 0.2 h) and 0.5 h provisioning: budget **1.7–2.9 T4 hours for eval**. Total about **5.2–7.4 T4 hours**. These are planning estimates scaled from the grounding run, not measured counting throughput.
