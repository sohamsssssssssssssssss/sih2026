# SatQuery AI status (22 Nov 2026)

See the [evidence index](evidence/INDEX.md) for commit-pinned sources and the [Capabilities page](../README.md#run-the-demo-locally) for the demo status panel.

## Validated (engineering checks, not model accuracy)

- **Live scene fetch**. Earth Search Sentinel-2 L2A and Planetary Computer Sentinel-1 RTC use 120 × 120 windows. S2 has a 60-second per-read timeout (`ecb651e`). The 20-second overall deadline includes place lookup, STAC search and band reads (`5a778ba`). On expiry Ask displays “Live fetch timed out after Ns — showing cached scene from <date>” when a matching backup exists, or returns a clear refusal. [Integration log](plan/INTEGRATION_LOG.md#2026-11-20--live-fetch-deadline-and-mumbai-fixture)
- **Optical inputs and backups**. Earth Search inputs could be 0.1 reflectance too dark when the BOA offset was applied twice. The fetch fix is in `84d7f57`. The Ludhiana, Delhi and Mumbai backups were regenerated in `404039f`, and the separate cloudy-Mumbai demo fixture was corrected in `980cab7`. The original TIFFs are retained. The manifest records five active, checksum-verified backup chips. Offline unknown place names are refused. [Backup manifest](../data/fresh-backups/manifest.json) · [Integration log](plan/INTEGRATION_LOG.md#2026-11-20--sentinel-2-boa-offset-and-regenerated-backups)
- **Judge-style HTTP acceptance**: 5/5 checks passed on Mac CPU on 18 Nov (land cover, flood, change refusal, outside-India refusal, cloud refusal), each with a trace. Source: `docs/plan/E2E_ACCEPTANCE.md:3`, `:9-13`.
- **Latest test totals**. See the integration log for the full suite and production browser checks. [Integration log](plan/INTEGRATION_LOG.md)

## Live on the demo Mac

- **Land cover**. Europe-trained BigEarthNet checkpoints serve uncalibrated scores with `confidence: null`. Built areas ranked first in live Ludhiana (**0.955**) and Delhi (**0.949**), and cropland ranked first on the Punjab fixture (**0.378**). These are uncalibrated presence scores. The transfer benchmark still records an India–Europe gap (S1 0.516 vs 0.688, S2 0.576 vs 0.915 mAP). [Recorded API results](plan/INTEGRATION_LOG.md#2026-11-20--sentinel-2-boa-offset-and-regenerated-backups) · [Transfer results](plan/RESULTS.md)
- **Mac VQA**. Ask serves the pinned 8-bit MLX B13 worker with `SATQUERY_VQA_MLX=1` (`1273a83`). On the RSVQA-LR test sample (**400 questions**), B13 achieved **73.25%** macro (95% CI **69.99–76.50%**), base **54.50%**, and train-majority **57.25%**. The real-image advantage over grey was **11.75 points** (95% CI **7.50–16.00**). The run recorded **0 malformed answers** and **0.393 s** median tool latency. G6 run 2 kept at least **3.227 GiB** available against the **3 GiB** bar. [Fresh-test gate `78cf3fc`](gates/VQA-MAC-FRESH-TEST.md) · [Results `8231a76` and `cca98d0`](../results/vqa-mac-fresh-test/REPORT.md)
- **Audit trail**. Each execution records a hash-chained trace. [Trace implementation](../orchestrator/trace.py)

## Counting validated on DIOR test

On 1,000 fresh DIOR test pairs, the counting adapter gets 73.5% exact against 31.8% for Grounding DINO and 50% for always-0, and passes the preregistered gate. Its main strength is recognising when a class is absent; on present objects it counts no better than base Qwen. Overall MAE is 1.823. On absent rows it correctly answers zero on 95.4%. On present rows exact accuracy is 51.6% versus 51.8% for base Qwen. Presence accuracy is 77.4%, and 10% of present-row replies are malformed. V1 failed the MAE check. Live counting uses the Linux NVIDIA CUDA profile with bitsandbytes. Live counting is available with the matching offline Apple MPS profile. Mac config, validated on DIOR test (V2-Mac), passed all four checks at 75.2% exact on the reused 1,000-row sample. The Mac-to-Kaggle parity decision remains FAIL. [V2-Mac report](../results/counting/v2-mac/REPORT.md) · [Mac parity result](../results/mac-adapter-parity/REPORT.md) · [V2 report](https://github.com/sohamsssssssssssssssss/sih2026/blob/13c4989ea350774558a3082385a5bbe8e83b269a/results/counting/v2/REPORT.md) · [V1 FAIL](https://github.com/sohamsssssssssssssssss/sih2026/blob/13c4989ea350774558a3082385a5bbe8e83b269a/results/counting/v1/REPORT.md)

## Experimental and in progress

- **Flood water (Sentinel-1 per-scene Otsu)**: India-test IoU 0.631 vs gate 0.65: FAIL; not tuned afterwards. India-test is 14 chips from one event. Source: `outputs/T07c-flood.md:3`, `:21`, `:28`; `core/tool_status.json:35-36`.
- **Grounding**. The sealed adapter passed its Kaggle gate on DIOR-RSVG and VRSBench. The offline Mac parity check passed. [Grounding report](https://github.com/sohamsssssssssssssssss/sih2026/blob/f1fa7ec2f71046c3ba937c95c381e03cd0f5a32b/results/grounding/adapter/REPORT.md) · [Mac parity result](../results/mac-adapter-parity/REPORT.md)
- **Mac/CUDA parity**. The 8-bit attempt (`705e505` / `3522388`) and the bf16 attempt (`3b5c02e` / `f598393`) remain failed on base-model malformed answers. Investigated base outputs shifted on near-ties, and bf16 also missed the app headroom gate. The fresh test measures performance and readiness of the 8-bit deployment on a held-out sample. [Attempt 1](../results/vqa-mac-parity/REPORT.md) · [Attempt 2](../results/vqa-mac-parity/attempt2/REPORT.md) · [Near-tie diagnosis](gates/VQA-MAC-PARITY-ATTEMPT2.md)
- **CUDA providers**. The PyTorch Qwen and Grounding DINO providers remain unavailable on the demo Mac. The frozen Qwen RSVQA-LR run recorded open accuracy **0.165** and binary accuracy **0.667**. [Provider behavior](plan/E2E_ACCEPTANCE.md) · [Frozen Qwen run](../results/RESCORE_NOTE.md)
- **Optical-SAR**: deterministic index and backscatter summaries, not a learned fusion model, and no accuracy evaluation of this deterministic tool. A separate learned late-fusion model passed FUSION-V1 on BigEarthNet under simulated cloud ([analysis](../results/fusion-v1/ANALYSIS.md)); it is not in the app. Source: `core/tool_status.json:18`.
- **Gate thresholds** (India rectangle, cloud 50%, nodata 50%, OOD 2σ): provisional guards, not calibrated cutoffs. Source: `core/gate.py:12-16`.

## Disabled or parked

- **India land-cover attempt 3: NOT PROMOTED.** G1 passed on held-out annual composites (S1 0.8834 vs 0.6891, S2 0.8828 vs 0.6589 mAP), and G3 passed on both sanity scenes. G2 failed (ECE improved in 2/10 comparisons vs 10/10 required). G4 failed. On paired single-date imagery, India minus Europe was −0.0406 mAP for S1 (95% CI [−0.0678, −0.0170]) and +0.1471 for S2 (95% CI [+0.1262, +0.1680]). Both modes needed a positive gain with the entire interval above zero. Ask keeps the Europe BigEarthNet checkpoints. [Attempt 3 score report](https://github.com/sohamsssssssssssssssss/sih2026/blob/2ed45bdfadd9c5767ecd6f78a9b6fbca3ad980c4/results/landcover-india-promotion/attempt3/REPORT.md#attempt-3-scored-results-24-nov-2026) · [Promotion decision](https://github.com/sohamsssssssssssssssss/sih2026/blob/2ed45bdfadd9c5767ecd6f78a9b6fbca3ad980c4/results/landcover-india-promotion/DECISION.md#attempt-3-decision-24-nov-2026)
- **Change QA**: disabled. CDVQA presence labels are predictable from question text alone (82.8%, 82.3%); pixel differencing (56.0%, 55.0%) did not beat train majority (56.2%, 55.5%). A separate learned change-map model (Siamese U-Net) passed its pre-registered gate on held-out OSCD cities (urban change, not India; [analysis](../results/change-v2/ANALYSIS.md)); the live app still refuses optical change questions. [Change QA decision](plan/DECISIONS.md) · [T18 baseline report](../results/t18/REPORT.md)
- **Flood U-Net**: parked. S1-only 0.897 vs gate > 0.9; S1+S2 worst chip 0.744 vs required > 0.95. Source: `docs/plan/DECISIONS.md:54`.

## Resolution evidence

- **Resolution**. LoveDA v3 used **200 tiles** and both real and grey controls for base and B13. At **10 m**, pooled presence accuracy was **0.5029** for base and **0.5043** for B13. Both were degenerate and neither had a pooled real-minus-grey interval that excluded zero. V2 had an always-yes building result at 10 m under its own question protocol. [Ladder v3 report](../results/ladder-v3/REPORT.md) · [Ladder v2 analysis](../results/ladder-v2/ANALYSIS.md)

## Not evaluated

- No evaluation on ISRO/SAC products (Cartosat, RISAT). Source: `docs/research/ps-requirement-gap-matrix.md`.
