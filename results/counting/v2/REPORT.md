# Counting V2 verdict: PASS

The registered [Counting V2 gate](../../../docs/gates/COUNTING-V2.md) passed all four checks. V1 remains **FAIL** ([V1 report](../v1/REPORT.md)). This is a single-seed DIOR test result on 1,000 fresh pairs (500 present, 500 absent). It makes no claim about Cartosat, RISAT or the resolution gate.

| Condition | Exact | MAE | Within ±1 | Malformed |
| --- | ---: | ---: | ---: | ---: |
| adapter-real | 73.5% | 1.823 | 84.2% | 5.2% |
| adapter-shuffled | 47.4% | 2.811 | 72.1% | 2.4% |
| adapter-grey | 50.0% | 2.431 | 74.9% | 0.0% |
| base-qwen (informational) | 56.3% | 1.917 | 82.3% | 0.0% |
| dino-035 | 31.8% | 2.275 | 77.2% | 0.0% |
| always-0 | 50.0% | 2.431 | 74.9% | 0.0% |

| Registered check | Paired difference | 95% interval | Result |
| --- | ---: | ---: | --- |
| Exact versus always-0 | +23.5 pp | [+20.6, +26.5] pp | PASS |
| MAE versus always-0 | −0.608 | [−0.860, −0.353] | PASS |
| Exact versus DINO @0.35 | +41.7 pp | [+37.9, +45.5] pp | PASS |
| Exact versus shuffled class | +26.1 pp | [+23.0, +29.1] pp | PASS |
| Exact versus grey image | +23.5 pp | [+20.6, +26.5] pp | PASS |

The shuffled control had 56 same-class donors.

## Limitation: the gain is mostly on absent objects

Base Qwen is informational under the gate and does not affect the verdict. Compared with it, the adapter's gain comes almost entirely from absent rows.

| Split | Metric | adapter-real | base-qwen |
| --- | --- | ---: | ---: |
| Absent (n=500) | Exact (says 0) | 95.4% | 60.8% |
| Present (n=500) | Exact count | 51.6% | 51.8% |
| Present (n=500) | MAE | 3.556 | 2.704 |
| Present (n=500) | Presence accuracy | 77.4% | 95.8% |
| Present (n=500) | Malformed | 10.0% | 0.0% |

The supported claim is: the adapter beats Grounding DINO @0.35 and the always-0 baseline, and its main strength is recognising when a class is absent. On images where the class is present, it counts no better than base Qwen, misses the object more often and produces more malformed replies.

## Provenance

The sealed V1 adapter was used without retraining (receipt `6714e0ba41d6474604f35bd31ab8142e8afddc5976f8896a9e23da17bdfcd3b1`, weight `d43e6bab402bb521385b5318308a8f507988f858ce7d2e96829360ce3681a579`). The gate (`12d2a7c`) was committed before the manifest (`e5828c0`), and the manifest before the eval. The eval ran at commit `3d0d9947ecdba9678a6829bd1783bc5f32f3d0fa`. `scores.json` records manifest SHA-256 `8770896c20454ea704a66de4d285bcc4e7e9509cd415ac30dc554002041f79c2`, which matches [MANIFEST-V2.json](../MANIFEST-V2.json), and pack SHA-256 `035adab38dd1a1a3ebba097f38351f282ae7c6a0b751b3bcd8d9477b5f3cb53b`. The Kaggle cell verified all six output files against `SHA256SUMS` and printed `Counting v2 verdict: PASS`. The [aggregate scores](scores.json) are copied unchanged from the run output (SHA-256 `0a8237b0d8f93e266f2f15ebed9c064ae24d6c3175197dbf238009adb4560a4e`). No per-row predictions, rows or images are tracked.
