# CHANGE-V2 analysis (OSCD, non-India cities)

Gate: [docs/gates/CHANGE-V2.md](../../docs/gates/CHANGE-V2.md) (9b5b6ae, Amendment 1 c723e88). Code: acc5abf. Numbers come from `results.json`; `REPORT.md` is the unedited runner output. Pack manifest `229de8cb…`. Outcome: **PASS**. Strongest baseline: CVA + Otsu per image (a), chosen on the 3 validation cities (aguasclaras, mumbai, paris) before the test cities were scored. Model: best validation epoch 31, probability threshold 0.08.

## Claim

On held-out OSCD cities (urban change, not India), a Siamese U-Net roughly doubles change-map F1 over the best classical baseline (0.56 vs 0.26); pre-registered gate passed.

## Results (pooled over the 10 OSCD test cities)

| Method | F1 | IoU |
| --- | ---: | ---: |
| Siamese U-Net | 0.559 | 0.388 |
| (a) CVA + Otsu per image | 0.259 | 0.149 |
| (b) CVA, tuned global threshold | 0.230 | 0.130 |
| (c) Differencing, tuned threshold | 0.255 | 0.146 |
| (d) All-no-change | 0.000 | 0.000 |

- Model minus strongest baseline (a): **+0.300 [0.169, 0.401]**, city-cluster bootstrap (1,000 resamples, seed 17). The recomputation from the stored per-city counts reproduces these numbers exactly.
- The model beats baseline (a) in all 10 test cities. Best: montpellier 0.762, lasvegas 0.688. Weakest: valencia 0.036, norcia 0.272, saclay_w 0.291; all baselines are also weak there.
- Gate conditions recomputed from `results.json`: (a) difference > 0 with CI lower bound 0.169 > 0, pass; (b) identical-pair change fraction, max over cities, 0.0000 <= 0.01, pass; (c) swap agreement 1.0000 >= 0.99, pass; (d) F1 0.559 > 0.000, pass.
- The validation F1 of the selected model (0.262) is far below its test F1. The validation cities have little change (mumbai and paris especially), and F1 depends strongly on the change share, so absolute F1 values are not comparable across sets.
- Runner time 137 s on a Tesla T4 (about 3 min with set-up).

## Caveats

1. Controls (b) and (c) pass largely by construction. Swap invariance follows from the absolute-difference architecture, and identical-pair behaviour was also trained through the declared 10% identical-pair augmentation. They confirm the implementation, not extra robustness.
2. F1 0.56 means many errors remain, and per-city results vary widely (0.04 to 0.76).
3. Only 10 test cities, so the CI is wide. The data are urban change (buildings, roads), not floods or crops. One training seed. The test labels have been public since 2020, so the procedure was pre-registered, not blind. The date-2 bands of four cities (saclay_e, abudhabi, hongkong, saclay_w) were resampled by the dataset authors with an unknown method.
4. Not India. The only Indian city (mumbai) was a validation city, so there is no Indian test city.

## Not claimed

India performance, flood or crop change, that change detection is solved, that change detection is in the demo, or any comparison to published OSCD numbers.
