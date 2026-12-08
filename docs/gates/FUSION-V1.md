# FUSION-V1 preregistration: S1+S2 land cover under simulated cloud

Registered 9 Dec 2026, before any FUSION-V1 code, training or evaluation. This gate and its thresholds do not change after a run.

## 1. Claim tested

A model that fuses Sentinel-1 and Sentinel-2 beats a Sentinel-2-only model at multi-label land cover when the Sentinel-2 input is degraded by **simulated cloud**. The data is BigEarthNet (Europe), not India. Every result title, table caption and chart title must contain the words "simulated cloud".

## Prior evidence

- **Runner:** [ben/landcover.py](../../ben/landcover.py). The version that produced the clear-sky results is commit `af4b4c4` (file SHA-256 `faa4977aaed59fd66f5a60bb5e7cb8fb11d53ba9626f9b0f0bf6d57a03e149f6`). The copy on `integration/spine-v1` adds checkpoint saving from `4707d4c` (SHA-256 `98ba751a9c475708a78d685816eb485e88a8a4a6ad08f1898d363aecfcea9455`).
- **Clear-sky result:** `results/ben-landcover/ben-landcover-compare-s1s2-vs-s2.json` on `feature/ben-landcover`, commit `99f27ea`. Stacked-band S1+S2 minus S2-only test macro mAP was +0.0029 (95% CI −0.0083 to +0.0134): 0.6283 against 0.6254, training seed 17. No gain on clear sky. Provenance is in `results/ben-landcover/SOURCE.md` at the same commit. No clear-sky number is reused as a FUSION-V1 result.

## Data

Pack `ben-pilot-20k` (BigEarthNet v2 / reBEN pilot). `MANIFEST.json` SHA-256 **`dc9c43adf76103811a579060fae0688ef9b281d610e1d2e27e5e8ee81c1ae876`**. The runner verifies the manifest hashes and stops on a mismatch.

- **Split:** official metadata split, train 12,000 / validation 2,000 / test 6,000.
- **Labels:** the 19 CLC classes in the pack's `classes.json`, multi-label.
- **Patches:** 120×120 px at 10 m.
- **Bands:** S2 `B02, B03, B04, B08` (uint16, `s2_10m.npy`). S1 `VV, VH` (dB, float16, `s1.npy`). Other S2 bands in the pack are not used.
- **Pairing:** each `patch_id` (S2) is paired with the `s1_name` given by reBEN metadata. The acquisition gap over the 20,000 pairs is 0.73 days median, 2.3 days at the 95th percentile and 5.7 days maximum.
- **Selection:** candidates with the cloud/shadow and snow flags false, S1 and S2 names present and at least one Q&A row, ranked per split with seed 17. The builder scripts are outside this repository (`~/ben-work`): `make_selection.py` SHA-256 `58438193fe704456c152a2c1971865da2a1d7098692fb315c301fbafe8381b21`, `pack.py` SHA-256 `f904305e5d21c70b9dc53e1889d8ad8689bb310f8ef5ff553cf36b11911e8186`.

## 2. Cloud simulation

- **Noise field:** a 120×120 float64 standard-normal array, smoothed with `scipy.ndimage.gaussian_filter(sigma=10, mode="reflect")` (10 px = 100 m).
- **Exact coverage:** for coverage `c`, mask the `round(c × 14,400)` pixels with the highest field values. Break ties by lower flat index.
- **Fill:** each masked pixel is set to raw digital number **B02 = 6000, B03 = 6000, B04 = 6000, B08 = 6000** (reflectance 0.60), before the ÷10000 scaling and normalisation. All four bands share one spatial mask. S1 is never masked. These values are above the clean-train 99th percentile of each band (2938, 2768, 2934, 5560).
- **Normalisation:** the cloud value is written into the raw digital numbers **before** band normalisation. Normalisation uses the existing runner's statistics, computed on clean train pixels and unchanged by the cloud.
- **Validation and test masks:** coverage **0, 25, 50 and 75%**. One field per patch, from `numpy.random.default_rng([17, int.from_bytes(hashlib.sha256(patch_id.encode()).digest()[:8], "big")])`, thresholded at each level, so the masks are nested. The same masks apply to every model.
- **Training augmentation:** for every model that sees S2, each sample at each step gets coverage drawn uniformly from 0 to 75% and a fresh field, from a generator seeded by the training seed. The fill is applied before the existing flips and rotations.

The mask generator's source file SHA-256 is recorded in the results.

## 3. Models and training

Shared by all trained models, taken from the existing runner: ResNet-18 from scratch (`weights=None`), 30 epochs, batch 128, AdamW with lr 1e-3 and weight decay 1e-4, cosine schedule to epoch 30, BCEWithLogits, AMP on CUDA, random flips and 90° rotations.

**Training seed 0** for every model (initialisation, batch order, augmentation). **Seed 17** for evaluation masks, bootstrap and the S1 shuffle. The existing runner uses 17 for everything, so the FUSION-V1 runner must separate the two.

| Model | Definition |
| --- | --- |
| S2-only | 4 input channels, cloud augmentation |
| S1-only | 2 input channels |
| Late fusion | mean of the S2-only and S1-only logits. No training of its own |
| Early fusion | 6 stacked channels (VV, VH, B02, B03, B04, B08), cloud augmentation on the S2 channels |
| Mid fusion | two ResNet-18 encoders (2 and 4 channels), their 512-feature pooled outputs concatenated into one linear layer with 19 outputs, cloud augmentation on S2. About twice the parameters of the other models |

**Epoch selection:** every model that sees S2 keeps the epoch with the highest validation macro mAP at 50% cloud. S1-only keeps the epoch with the best validation macro mAP (no cloud applies to it). Ties keep the earlier epoch.

## 4. Fusion variant selection

Choose **one** of late, early and mid fusion: the highest validation macro mAP at 50% cloud. Ties go to late, then early, then mid. Write the selection record before any test evaluation. Only the selected variant is tested against S2-only for the pass rule. The other two are reported as secondary and cannot change the outcome.

## 5. Metric and intervals

Test **macro mAP**, as defined by `macro_map` in the existing runner: `sklearn.metrics.average_precision_score` per class, averaged with equal weight over the classes that have at least one test positive. The number of skipped classes is reported.

Intervals are 95% percentile bootstrap over the 6,000 test patches: **1,000 resamples, seed 17**, paired, with identical resamples for both sides of a difference. Each model is evaluated once on test at each coverage level.

## 6. Pass rule (all four required)

Differences are selected fusion minus S2-only, on the same test masks.

- **(a)** At 50% cloud: the difference is above 0 and the lower bound of its 95% CI is above 0.
- **(b)** At 75% cloud: the same as (a).
- **(c)** At 0% cloud: the fusion mAP is at least the S2-only mAP minus 0.01 (point estimate).
- **(d)** Control at 75% cloud: shuffle S1 across test patches, keeping S2, masks and labels in place. With `p = numpy.random.default_rng(17).permutation(n)`, patch `p[i]` takes the S1 of patch `p[(i + 1) % n]`, so no patch keeps its own S1. For late fusion the same mapping is applied to the S1-only logits. The lower bound of the CI of (shuffled fusion − S2-only) must be at or below 0. This checks that the gain comes from the matched SAR.

The 25% level is reported and is not part of the pass rule.

## 7. If it fails

The outcome is FAIL if any condition fails. Report the per-level numbers and the failed conditions, with this wording:

- if (b), (c) and (d) pass and (a) fails: "SAR helps only above 50% simulated cloud (tested at 75%)";
- if (d) fails, or (a) and (b) both fail: "no gain from SAR under simulated cloud";
- otherwise: state which condition failed, with its numbers.

The fusion tool stays the current deterministic S1/S2 summary (`optical-sar-deterministic`, [core/tools/optical_sar.py](../../core/tools/optical_sar.py)), and its status stays `experimental_unvalidated`. No FUSION-V1 model is served.

## 8. If it passes

A `fusion_landcover` route (it does not exist yet) may serve the selected variant when scene cloud cover exceeds a threshold. **A later gate sets the threshold.** Nothing is routed until then. Provenance shows both the S1 and S2 scenes, and the label reads "validated on BigEarthNet, simulated cloud".

## 9. Limitations, stated before the run

- One training seed. The bootstrap interval covers test sampling only, not training variance.
- The cloud is simulated: an opaque constant fill only, with no haze, thin cloud or cloud shadow. A model can detect the fill exactly, which real cloud does not allow.
- Mid and late fusion have about twice the parameters of S2-only. The shuffled-S1 control (6d) is there to rule that out as the source of any gain.
- Europe, not India.
- The live app's cloud figure is scene-level metadata and does not measure cloud on the analysed chip.
- Radar was still improving at epoch 30 in the clear-sky run, so its contribution may be understated.
- The pack's cloud/shadow filter removed no patches, so "clean" S2 depends on reBEN's upstream filtering.
- Two classes have fewer than 30 test positives, so their AP is unreliable.

## 10. Budget and outputs

About 2 GPU hours on Kaggle (T4). The three clear-sky runs took 274–342 s each.

The runner is committed before the run. `results/fusion-v1/` holds **aggregates only**: macro mAP and CI per model and level, the differences and the control, the selection record, the pass/fail result per condition, the config hash, the mask generator hash, the pack manifest hash and the code commit. Per-patch logits, masks and checkpoints stay outside the repository. Their SHA-256 hashes may be recorded.

## Amendment 1 (9 Dec 2026, before any code or run)

- States that the cloud value is written before normalisation (section 2) and how S1-only selects its epoch (section 3).
- Adds the parameter-count limitation (section 9).
- Changes the shuffle in 6(d). The plain permutation registered first can leave a patch with its own S1. The replacement cannot.

No threshold or pass condition changed.
