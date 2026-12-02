# Counting V2 preregistration

Registered 2 Dec 2026, before drawing the V2 eval sample and before any V2 inference or scoring. V1 remains **FAIL**. Its unbounded parser accepted extremely large integer replies, which dominated MAE. This gate follows that observed V1 failure. See the [V1 report](../../results/counting/v1/REPORT.md) and [informational diagnosis](../../results/counting/v1/POSTHOC-V1.md).

## One protocol change

Under the [V1 gate](COUNTING-V1.md), an otherwise valid integer prediction above **999** is now malformed. This rule applies equally to adapter real, adapter shuffled, adapter grey, base Qwen, DINO @0.35 and always-0. A malformed prediction is a miss and carries the existing MAE penalty of `max(true, 10)`. The bound applies to predictions. Gold counts and all frozen denominators retain the V1 definitions.

## Fresh eval

Draw exactly 1,000 previously unscored pairs from the same pinned DIOR VOC test source. Exclude every image used in any frozen V1 split (train, select and eval) or in the earlier 1,000-pair DIOR count sample at `1837259`. Use V1's image validity checks and deterministic eval selection order with seed 17. Draw one image per pair, with 25 present and 25 absent pairs for each of the 20 DIOR classes. Stop the freeze on any shortfall. Freeze these rows before inference. Keep rows and images private and publish only aggregate inventory and hashes.

## Fixed protocol

Use the original sealed V1 adapter, with receipt SHA-256 `6714e0ba41d6474604f35bd31ab8142e8afddc5976f8896a9e23da17bdfcd3b1` and weight SHA-256 `d43e6bab402bb521385b5318308a8f507988f858ce7d2e96829360ce3681a579`. There is no retraining or new model selection. The [V1 gate](COUNTING-V1.md) and [training clarification](COUNTING-V1-CLARIFICATION.md) govern the original training. V2 inherits the prompt, greedy decoding with at most 8 new tokens, both baselines, both controls, all metrics and denominator rules, the paired 10,000-draw bootstrap with seed 17 and linear percentile intervals, and all four strict PASS checks. Base Qwen remains informational. Claims remain limited to the single-seed DIOR test evaluation.
