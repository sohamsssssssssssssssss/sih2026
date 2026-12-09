# CHANGE-V2 preregistration: Siamese U-Net vs classical baselines on OSCD

Registered 9 Dec 2026, before any CHANGE-V2 data pack, code, training or evaluation. This gate and its thresholds do not change after a run. Docs only: nothing in this commit downloads, builds or trains anything.

## 1. Claim tested

A small learned Siamese U-Net produces better **optical change maps** than classical baselines (CVA, image differencing) on the held-out test cities of OSCD. The data are urban change in Europe and other global cities, **not India**, and the result is not a validation for India. Every result title, table caption and chart title must contain the words "OSCD (non-India cities)".

## Prior evidence and existing change code

Why change answers must come from a map: CDVQA (`docs/hypotheses/T18.md`, preregistered at `49f6476`; results `results/t18/REPORT.md` at `5b741b9`; summary in `docs/plan/DECISIONS.md`, 18 Nov 2026 entry) found that CDVQA presence labels are predictable from the question text alone (82.8% and 82.3% on the two test splits). Pixel differencing (56.0% and 55.0%) did not beat the train majority (56.2% and 55.5%). H1 failed. `DECISIONS.md` cites the same work as `86cdf97` (prereg) and `1d0cbaf` (results), and the G3 identical-input finding as `89fc5bf`; all three commits exist in this repository, and the two sets of T18 hashes are not reconciled here. Change QA has been disabled since. (`results/t13b/REPORT.md` is the India land-cover adaptation study, not the question-prior finding.)

Existing change code in this repository (none of it is trained on OSCD, none is reused as a CHANGE-V2 result):

| Path | Last commit | What it is |
| --- | --- | --- |
| `change/diff_baseline.py`, `change/report_t18.py` | `5b741b9` | T18 CDVQA pixel and language baselines (RGB differencing, TF-IDF question-only) |
| `core/tools/change.py` | `7bfb179` | `change-deterministic` tool in the registry; disabled |
| `models/change/model.py` | `a2a0a07` | Deterministic bi-temporal NDVI/NDWI difference, fixed threshold 0.1 (heuristic, uncalibrated), plus the S1 water-change dispatch |
| `models/change/sar_water.py` | `959a014` | Sentinel-1 water change (tiled Otsu after Chini et al. 2017) |
| `scripts/s1_offline_change.py` | `0fc4c40` | Offline S1 change script |
| `docs/change-baseline.md` | `0ed8357` | Description of the above |

No CVA, OSCD or Siamese code exists yet.

## 2. Data

**OSCD** (Onera Satellite Change Detection; Daudt, Le Saux, Boulch, Gousseau, IGARSS 2018, DOI 10.1109/IGARSS.2018.8518015; dataset DOI 10.21227/asqe-7s69). Facts below were read on 9 Dec 2026 from the IEEE DataPort page (<https://ieee-dataport.org/open-access/oscd-onera-satellite-change-detection>), the project page (<https://rcdaudt.github.io/oscd>) and the paper's ar5iv text (<https://ar5iv.arxiv.org/html/1810.08468>). The data archive itself (login required) was **not** opened.

Confirmed:
- 24 pairs of Sentinel-2 images, 2015 to 2018, "chosen worldwide"; about 600 × 600 px at 10 m each. Registered with GEFolki; the older image is the reference. Where image sizes differ, the older image's 10 m resolution is used.
- 13 bands. Native resolutions 10, 20 and 60 m. The archive has `imgs_1_rect` and `imgs_2_rect`, "the same images ... resampled at 10m resolution and cropped accordingly".
- Pixel-level labels for all 14 training and 10 test pairs. Train labels: `cm.png` (0 / 255) and `cm.tif` (0 = no change, 1 = change). Test labels were first withheld and were released in June 2020 as a separate archive ("Test label images"). **The test labels are therefore public, not blind.** This gate relies on the pre-registered procedure, not on secrecy.
- Labels mark urban growth and artificialisation changes only, drawn by hand from true-colour pairs. Natural change (vegetation, tides) is not labelled.
- The split is in `train.txt` and `test.txt` in the archive.
- Licence: **conflicting statements.** The DataPort metadata field says Creative Commons Attribution (CC BY 4.0). Its instructions say the change maps are CC BY-NC-SA and ask commercial users to contact the authors. The imagery carries the notice "modified Copernicus data from 2015-2018". Treat BY-NC-SA as binding. Consequence: research use only, no redistribution of the data or labels from this repository, and any later commercial use of weights trained on these labels needs the authors' permission.

**Not confirmed from the sources read** (the runner records them from the data and must stop if the 14/10 counts differ):
- City names in the train and test lists. Only "Rio" and "Montpellier" are named in the paper (both test images). The runner records the SHA-256 of `train.txt` and `test.txt`.
- Total pixel count and change-pixel count or share. The paper says only that no-change pixels outnumber change pixels "many times". The runner records both per city and pooled.
- Which resampling method produced the `_rect` files.
- Per-pair acquisition dates.
- The data archive's own hash. The runner records SHA-256 of every file it reads.

**Splits.** Official split, 14 train / 10 test. **Validation:** 3 of the 14 train cities, `numpy.random.default_rng(17).choice(sorted_train_city_names, 3, replace=False)`, held out from training. Training uses the other 11. The 10 test cities are touched once, after the selection record is written.

**Bands and inputs.** B02, B03, B04, B08 at 10 m (the live app's S2 input), taken from the `_rect` images. Values are used as stored in the files. **Normalisation:** per-band mean and standard deviation over the 11 training cities, both dates pooled, applied to every city and to the baselines. Nothing is fitted on validation or test cities.

## 3. Baselines

All four work on the same normalised 4-band inputs. Each map is a binary change map at the city's native grid.

- **(a) CVA + Otsu per image:** change magnitude = Euclidean norm of the 4-band difference; threshold = Otsu on that city's magnitude histogram (256 bins).
- **(b) CVA, one global threshold:** same magnitude; one threshold for all cities, chosen on the 3 validation cities to maximise pooled change-class F1, over a grid of 0.1-percentile steps (0.5 to 99.9) of the pooled validation magnitudes. Frozen before test.
- **(c) Image differencing + threshold:** absolute difference of the per-pixel mean over the 4 bands; threshold tuned on the validation cities exactly as in (b).
- **(d) All-no-change prior:** predicts no change everywhere. Its change-class F1 is 0 by definition (zero true positives).

**Strongest baseline** = the one of (a), (b), (c) with the highest pooled validation F1 (ties go to a, then b, then c). It is written to the selection record before any test evaluation. Test F1 and IoU of all four baselines are reported. If another baseline turns out higher on test, that is reported and does not change the outcome.

## 4. Model

Small Siamese U-Net, trained from scratch.

- **Encoder (shared weights):** 4 levels, 16, 32, 64, 128 channels; each level two 3×3 conv, BatchNorm, ReLU; 2×2 max pool; 256-channel bottleneck at the lowest level.
- **Fusion:** at every level and at the bottleneck, the absolute difference of the two dates' features, |f(t1) − f(t2)|. Nothing else from the two dates is concatenated. Swapping t1 and t2 gives the same map by construction.
- **Decoder:** standard U-Net up path using the difference features as skips, one logit channel, sigmoid.
- **Training data:** random 96 × 96 crops from the 11 training cities. Flips and 90° rotations, applied identically to both dates and the label. With probability 0.1 a sample is replaced by an identical pair (t1, t1) with an all-zero label. This is a training choice, not tuned on test.
- **Loss:** BCE + soft Dice, equal weights.
- **Optimiser:** AdamW, lr 1e-3, weight decay 1e-4, cosine schedule to 0 over 60 epochs. Batch 16. One epoch = 64 batches (1,024 crops). AMP on CUDA.
- **Seed:** training seed 0 (initialisation, crops, augmentation). Seed 17 for validation selection and the bootstrap.
- **Inference:** whole city in one pass, reflect-padded to a multiple of 16 and cropped back; BatchNorm in eval mode.
- **Threshold and epoch:** after each epoch compute validation probabilities, sweep the threshold 0.01 to 0.99 in steps of 0.01 and take the pooled validation change F1 at its best threshold. Keep the epoch with the highest such F1 (ties keep the earlier epoch). That epoch's threshold is then **frozen**. The test cities are scored at that epoch and threshold, once.

## 5. Metrics

Change-class **F1** (main) and **IoU**, pixels pooled over the 10 test cities (sum TP, FP, FN across cities, then compute). A per-city F1 table is also reported. If TP+FP+FN = 0 in a resample, F1 is 0.

## 6. Confidence interval

City-level cluster bootstrap: resample the 10 test cities with replacement, 1,000 resamples, seed 17, recompute pooled F1 from the resampled cities' counts, 95% percentile interval on **model F1 − strongest-baseline F1**, with identical resamples for both. **With 10 test cities this interval will be wide**, and a point-estimate gain that is large in pixels can still have a CI that includes 0.

## 7. Pass rule (all four required)

- **(a)** Model F1 − strongest-baseline F1 > 0 and its 95% CI excludes 0 (lower bound above 0).
- **(b)** Identical-pair control: for each of the 10 test cities, run the model on (t1, t1). Every city must have at most 1% of pixels predicted as change at the frozen threshold.
- **(c)** Swap control: maps for (t1, t2) and (t2, t1) at the frozen threshold agree on at least 99% of pixels, pooled over the test cities.
- **(d)** Model F1 > all-no-change prior F1. Expected to hold trivially; recorded anyway.

## 8. QA layer (not part of the pass rule)

"Did X change?" and "what % changed?" answers are computed **only from the change map** (changed-pixel count, fraction, optional region mask). No answer path reads the question text for the result; the question only selects the region and the wording of the reply. Unit tests will show that one fixed map gives the same answer for any wording of the question. This is a design requirement because of the CDVQA question-prior finding above, and it is not evidence of model quality.

## 9. If it fails

- If (a) fails: the app keeps refusing optical change questions, and the comparison is reported with the numbers.
- If (a) passes but (b) or (c) fails: the outcome is FAIL and the model is not shipped.
- If only (d) fails: FAIL, with numbers.
- Either way the Sentinel-1 water-change path stays labelled experimental.

## 10. If it passes

A change route for two-scene optical questions may serve the model, labelled "validated on OSCD (non-India cities)", with the change map shown as evidence. **Route wiring happens after the finale.** Nothing is routed by this gate alone, and no threshold or scene-selection rule for the live app is set here.

## 11. Limitations, stated before the run

- Only 10 test cities; the CI is wide.
- OSCD labels urban change. Floods, crops and other natural change are not labelled and are not tested.
- One training seed; the bootstrap covers test-city sampling, not training variance.
- Not India. Public test labels. Licence restricts commercial use.
- Labels are manual and sparse (change pixels are a small share), and F1 depends strongly on that share.
- The pairs are co-registered by the dataset authors; the live app's registration guarantees are separate.
- The `_rect` images were resampled by the dataset authors; B02, B03, B04 and B08 are native 10 m bands, but this was not checked in the archive.
- The strongest baseline is chosen on 3 validation cities, so that choice is noisy.

## 12. Budget and outputs

About 4 GPU hours on Kaggle (T4). `results/change-v2/` holds **aggregates only**: per-city and pooled F1 and IoU for the model and all baselines, the CIs, thresholds, the selection record (validation cities, strongest baseline, epoch, threshold), pass/fail per condition, the config hash, the runner's code commit and the data file hashes. No imagery, per-pixel or per-row predictions, or checkpoints are committed.

## Amendment 1 (9 Dec 2026, before any run: data facts from the archive)

The archive was opened for the first time after registration. It corrects three data facts quoted in section 2. No threshold, metric, split, baseline, model, control or pass rule changes.

1. **Labels.** In the archive, `<city>-cm.tif` holds **1 = no change and 2 = change** (not 0 and 1 as quoted in section 2). Change = TIF value 2 and no change = value 1, for all 24 cities. The `cm.png` files are not used anywhere (one of them, aguasclaras, is not a clean 0/255 image). The runner stops with an error on any other TIF value.
2. **Bands.** The `_rect` B02, B03, B04 and B08 are used for all cities, as registered, because t1 and t2 must share one grid. They are bit-identical to the native files except for the date-2 bands of **saclay_e, abudhabi and hongkong (train) and saclay_w (test)**, where the native date-2 grid differs from the date-1 grid and the dataset authors resampled it with an unknown method. This is a limitation. (The section 2 note that the paper says about 600 × 600 px is also loose: city sizes run from 241 × 385 to 1180 × 1070.)
3. **Counts.** Train: 6,517,578 px, 149,190 change (2.3%). Test: 3,077,936 px, 159,077 change (5.2%). The test change share is more than twice the train share. This is a limitation for F1, which depends on the change share. Thresholds are chosen on the validation cities, not tuned to test.

The 14 / 10 split, the city lists, the dates and the uint16 dtype matched the gate's expectations.
