# Counting V1 verdict: FAIL

The registered [Counting V1 gate](../../../docs/gates/COUNTING-V1.md) failed check 2, adapter MAE versus always-0. Counting remains `experimental_unvalidated` for this result. The registered protocol and verdict stand. This is a single-seed DIOR test result.

| Condition | Exact | MAE |
| --- | ---: | ---: |
| adapter-real | 75.4% | 870,649.298 |
| adapter-shuffled | 46.6% | 222,615.318 |
| adapter-grey | 50.0% | 2.461 |
| base-qwen | 55.2% | 1.862 |
| dino-035 | 29.8% | 2.299 |
| always-0 | 50.0% | 2.461 |

| Registered check | Paired difference | 95% interval | Result |
| --- | ---: | ---: | --- |
| Exact versus always-0 | +25.4 pp | [+22.4, +28.5] pp | PASS |
| MAE versus always-0 | +870,646.837 | [+616,513.398, +1,150,105.598] | **FAIL** |
| Exact versus DINO @0.35 | +45.6 pp | [+42.0, +49.2] pp | PASS |
| Exact versus shuffled class | +28.8 pp | [+25.6, +32.0] pp | PASS |
| Exact versus grey image | +25.4 pp | [+22.4, +28.5] pp | PASS |

Kaggle run `notebook242320ee9d`. All six listed files passed checksum verification. The downloaded `SHA256SUMS` digest is `e1fe037ba38bfea0747c87d91b4763c9645551d28325e691a30510f30e2e0124`. The pinned V1 scorer reproduced the [aggregate scores](scores.json) against the frozen private rows. The scores file retains the original run provenance. The [outlier diagnosis](POSTHOC-V1.md) is informational.
