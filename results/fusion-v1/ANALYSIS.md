# FUSION-V1 analysis (simulated cloud)

Gate: [docs/gates/FUSION-V1.md](../../docs/gates/FUSION-V1.md) (amendment f2cf375). Code: c978178. Numbers come from `results.json`; `REPORT.md` is the unedited runner output. Outcome: **PASS**, selected variant **late fusion** (chosen on validation macro mAP at 50% simulated cloud: late 0.666, early 0.658, mid 0.656).

## Claim

On BigEarthNet (Europe) with simulated opaque cloud, late fusion of S2 and S1 beats S2-only; the gain grows with cloud (+0.03 at 0% to +0.06 at 75%). Pre-registered gate passed.

## Results (test macro mAP, simulated cloud)

| | 0% | 25% | 50% | 75% |
| --- | ---: | ---: | ---: | ---: |
| S2-only | 0.590 | 0.586 | 0.578 | 0.551 |
| S1-only (cloud-independent) | 0.570 | 0.570 | 0.570 | 0.570 |
| Late minus S2-only | +0.031 [0.018, 0.049] | +0.030 | +0.036 [0.023, 0.055] | +0.062 [0.048, 0.078] |

- Gate conditions recomputed from `results.json`: (a) 50% lower CI bound > 0, pass; (b) 75%, pass; (c) 0% fusion >= S2-only - 0.01, pass; (d) shuffled-S1 control at 75% has CI lower bound <= 0, pass (-0.207 [-0.219, -0.198]).
- Early and mid fusion are also positive at 50% and 75% (secondary, not gated).
- GPU time about 80 min (Tesla T4).

## Caveats

1. Late fusion averages two separately trained models. Part of the gain, especially the +0.03 at 0% cloud, may be an ensemble effect rather than SAR information. The gate had no S2+S2 ensemble control. The rise from +0.03 to +0.06 as cloud increases is the part best attributed to SAR.
2. The earlier clear-sky result was +0.003 (CI includes 0), from a different runner and model (af4b4c4, stacked bands, no cloud augmentation). The two are not directly comparable.
3. Simulated opaque cloud only; Europe, not India; one training seed; not in the live app.

## Not claimed

Real-cloud performance, India performance, that SAR always helps, or that fusion is in the demo.
