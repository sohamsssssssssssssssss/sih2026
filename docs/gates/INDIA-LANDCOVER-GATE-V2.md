# India land-cover gate v2

SEALED: 2026-12-20 by Soham. Based on build coverage only; no chip viewed, no label, model not run.

Supersedes v1 after coverage failure; see [V1-OUTCOME.md](../india-gate/V1-OUTCOME.md); v1 unchanged. Claims scope: results exclude high-altitude/snow terrain (Leh is dropped).

## Question

Do the Europe-trained BigEarthNet weights currently serving Ask rank the five land-cover classes above a class-frequency baseline on clear, single-date Sentinel-2 chips from fresh Indian regions labelled by people? The scope is the registered regions, dates and S2-only mode. The tool emits sigmoid of the maximum BEN member logit per class. These are uncalibrated presence scores. The gate measures ranking against visual interpretation and grants no national, calibration, SAR or India-model promotion claim. [Live tool](../../core/tools/landcover.py) · [Prior transfer and baselines](../plan/RESULTS.md#1-ben-land-cover--worldcover-transfer-kaggle-run-16-nov-2026)

## Fresh regions

Bboxes use WGS84 west, south, east, north. Each registered box is disjoint from the documented earlier chip/eval footprints in the exclusion inventory below. A state can contain multiple disjoint study areas. The bboxes and sampling defaults are in [regions.yaml](../../tools/india_gate/regions.yaml).

| Region | State / UT | Bbox | Coverage sought |
|---|---|---|---|
| Bengaluru | Karnataka | [77.40, 12.80, 77.75, 13.10] | Dense city, suburban fringe and urban lakes |
| Dhanbad | Jharkhand | [86.25, 23.65, 86.60, 23.94] | Coalfield and industrial settlements interspersed with vegetation |
| Kanpur | Uttar Pradesh | [80.10, 26.30, 80.48, 26.57] | Gangetic cropland, river and settlement mosaic upstream of the prior Bihar box |
| Loktak | Manipur | [93.67, 24.43, 93.96, 24.69] | Lake, wetland margins and adjoining fields |
| Rameswaram | Tamil Nadu | [79.18, 9.18, 79.43, 9.34] | Coastal scrub, sand and shallow sea south of the prior Cauvery box |
| Satpura | Madhya Pradesh | [78.22, 22.35, 78.60, 22.65] | Wooded uplands and a deciduous forest–grass mosaic around Pachmarhi |
| Visakhapatnam | Andhra Pradesh | [83.02, 17.58, 83.36, 17.89] | Eastern Ghats hill slopes, coastal city and port |

### Prior-region and scene exclusion inventory

- T02 WorldCover transfer, T13/T13b adaptation and promotion G1/G2 attempts 1–3 reused the six original Indian boxes below. Attempt 3 added the next ten boxes for composite training/held-out evaluation. G4 tested single-date S1/S2 on the same 16 patch grids. Exclude all 16 boxes. The pinned G4 index records the exact prior patch and source-item IDs by region. [T02 results](../plan/RESULTS.md#1-ben-land-cover--worldcover-transfer-kaggle-run-16-nov-2026) · [T13b protocol](../hypotheses/T13b.md) · [Attempt 3 and G4 protocol at 2ed45bd](https://github.com/sohamsssssssssssssssss/sih2026/blob/2ed45bdfadd9c5767ecd6f78a9b6fbca3ad980c4/docs/gates/LANDCOVER-INDIA-PROMOTION-ATTEMPT3.md) · [G4 scene index at 2ed45bd](https://github.com/sohamsssssssssssssssss/sih2026/tree/2ed45bdfadd9c5767ecd6f78a9b6fbca3ad980c4/results/landcover-india-promotion/attempt3/g4)
- G3 and integration exclude Ludhiana (`S2B_43REQ_20261028_0_L2A`, original and corrected windows) and Punjab WorldCover patch 0 (`tests/fixtures/punjab-s2.tif`). Other integration imagery includes Delhi (`S2B_43RGM_20261005_0_L2A`), Mumbai (`S2C_42QZG_20250829_0_L2A` and the separate cloudy/refusal item `S2C_43QBB_20250829_0_L2A`), Silchar S1 and Kosi S1. Exclude the active/superseded windows and the cloudy fixture. [Promotion decision](../../results/landcover-india-promotion/DECISION.md) · [Backup IDs and bboxes](../../data/fresh-backups/manifest.json) · [Cloudy Mumbai and demo fixtures](../plan/E2E_ACCEPTANCE.md#fixtures-and-cloud-provenance)
- Other India work to exclude covers the 68 Sen1Floods11 India chips across train/validation/test (including `India_900498` and `India_956930`), Kosi/Kiratpur 2024, Silchar/Barak 2022 and Aluva/lower Periyar 2018. The Sen1Floods11 pack manifest lists all 68 IDs and affine footprints. Their combined extent is [92.4014, 25.7105, 93.9652, 27.3203]. The project flood manifests record AOIs and item IDs. Also avoid the previously listed SAR AOIs: Mumbai coastal, Maharashtra farmland, Western Ghats forest, Konkan coast, and the flat-plain candidates in Kutch, Madhya Pradesh and Rajasthan. SAR planning candidates are excluded conservatively. [Flood pack manifest location](../../data/flood/REPORT.md) · [Flood AOIs](../../data/manifests/flood_events.v1.json) · [CDSE scenes](../../data/manifests/cdse/flood-runs.v1.json) · [SAR AOIs](../../data/sar_gate/order_scenes.py)
- No separate P29 India evaluation artifact was located in the available repository history. The freshness claim is bounded by the documented inventory.

| Prior WorldCover region | Excluded bbox (W, S, E, N) | Prior WorldCover region | Excluded bbox (W, S, E, N) |
|---|---|---|---|
| Punjab | [75.25, 30.25, 75.75, 30.75] | Hyderabad | [78.25, 17.25, 78.75, 17.75] |
| Delhi | [76.95, 28.35, 77.45, 28.85] | Marathwada | [75.25, 19.25, 75.75, 19.75] |
| Kerala | [76.25, 9.75, 76.75, 10.25] | Kodagu | [75.25, 12.25, 75.75, 12.75] |
| Sundarbans | [88.65, 21.65, 89.15, 22.15] | Garhwal | [78.25, 30.25, 78.75, 30.75] |
| Assam | [91.45, 25.95, 91.95, 26.45] | Gangetic (Bihar) | [85.25, 25.25, 85.75, 25.75] |
| Rajasthan | [70.65, 26.65, 71.15, 27.15] | Kutch | [69.25, 23.25, 69.75, 23.75] |
| Bastar | [81.25, 19.25, 81.75, 19.75] | Chilika | [85.25, 19.25, 85.75, 19.75] |
| Mizoram | [92.25, 23.25, 92.75, 23.75] | Cauvery | [79.25, 10.25, 79.75, 10.75] |

## Date window and quality rule

The fixed window is **2026-01-01 through 2026-04-30 inclusive, UTC**. This matches G4's season with a different year. After sealing, use Earth Search Sentinel-2 L2A, with the live tool's aligned native 10 m, 120 × 120 window centred on the asset pixel containing the sampled point (`Window(col-60, row-60, 120, 120)`). Use CHW bands `B02,B03,B04,B08` in `reflectance_x1e4`, applying the live BOA-offset handling once. Both PNGs come from that same window: RGB `B04,B03,B02`, false colour `B08,B04,B03`. Use an identical fixed linear mapping of reflectance [0, 0.30] to [0, 255] for every band and image, with clipping and no per-chip adjustment. [Live fetch and window](../../backend/fresh_scenes.py)

For each frozen centre, consider items with finite `eo:cloud_cover < 10%` in ascending order by (cloud percentage, UTC acquisition time, item ID). Take the first whose complete window lies inside its region bbox, uses a new source item ID relative to the historical inventory, has aligned finite pixels in all four bands and has **at most 10%** cloud/shadow/snow/invalid pixels on the chip. Use the Sentinel-2 scene-classification layer resampled to that grid by nearest neighbour. Count categories 0, 1, 3, 7, 8, 9, 10 and 11 in the union. Missing QA or unknown scaling disqualifies the item. Log every rejected item and its reason. If no item qualifies, record the centre as unavailable, preserve its chip ID and never replace it. Accept land and coastal water under the same rule.

## Sample size and selection

Sample 40 centres per region, 280 total across seven regions, with a usable minimum of 30 per region. v2 is the v1 centres and v1 assigned subset with every Leh ID removed; nothing is redrawn, reselected or filtered chip by chip. With 280 independent chips, a worst-case binomial prevalence interval has a rough 95% half-width of 5.9 percentage points. The corresponding half-widths are 15.5 points at 40 per region and 11.6 points for raw agreement at 71 paired chips. These are planning bounds for proportions. AP and kappa precision will depend on class prevalence, exclusions and clustering. Do not claim per-region power or national coverage.

Use Python 3.11 `random.Random(26167)`, iterate region IDs lexically, draw longitude uniformly then the sine of latitude uniformly, and keep a point if it is at least 2 km from every accepted point in that region (haversine, Earth radius 6,371 km). Assign IDs in acceptance order as `IG-<region>-<nnnn>`, starting at 0001. Stop if a region fails to fill after 1,000 proposals per requested point. Sort all IDs, draw a uniform sample without replacement using `random.Random(26168).sample`, and sort the selected IDs for the organiser. Use 25% rounded to the nearest integer with halves up (320 gives 80). Do this before availability or label filtering. Never top up or redraw after the freeze.

The coordinate-only inputs are frozen in git. Verify their SHA-256s before building any chip.

| File | Contents | SHA-256 |
|---|---|---|
| [chip-centres-v2.json](../india-gate/chip-centres-v2.json) | 280 centres, 40 in each of 7 regions | `669f2e3c862dcbb597b988550db4a3a20d103ed1beb8f400f38832db2a61a5c4` |
| [aalef-subset-v2.json](../india-gate/aalef-subset-v2.json) | 71 assigned chip IDs (v1 subset minus 9 Leh IDs) | `ee331b013787709edb5f3dd846c0ec10523af70514a94da07a70fe91a66ac08a` |
| `data/india-gate/build_manifest.csv` (local, not in git) | Frozen chip set: its non-Leh rows, 253 `ok` of 280 | `c83232fa73024671749fbbccfb68a6797fe7dbc86ca6eeb7885cb720792aeed7` |

## Labelling and agreement

Use the [labeller guide](../india-gate/LABELLER-GUIDE.md) and one CSV row per assigned ID, with this exact header:

```csv
chip_id,labeller,trees_present,shrub_grass_present,cropland_present,built_present,water_present,dominant_class,cloud_or_nodata,note
```

Sam (`sam`) labels all available chips. Aalef (`aalef`) labels only the 71 assigned IDs and works independently through the initial submission. Each rater receives only their assigned preview pairs, sheet and instructions via a private link. Use a separate private submission route. If Sam collects both sheets, he submits his own before opening Aalef's. Withhold model outputs, WorldCover maps and class priors from both raters. No chip-specific discussion or AI interpretation before both sheets are locked.

On a usable chip set `cloud_or_nodata=0` and use `1/0/?` for presence (clearly at/above ~5% of the full window, clearly below, or uncertain). A named dominant class must be marked present and be visibly predominant. Leave dominance blank when unresolved or none qualifies. If cloud, shadow or nodata hides at least half the window, or a centre has no qualifying image, keep its assigned row, set `cloud_or_nodata=1`, leave all five presence cells and `dominant_class` blank, and record the reason in `note`. An exclusion by either assigned rater excludes that chip from scoring. On Sam-only rows, use Sam's flag.

### Original agreement and adjudication

1. Validate, hash and lock both original sheets in `labels/india-gate/v1/`. Join on chip ID. Remove rows flagged by either rater and compute **original Cohen's kappa per class** on paired known binary values in Aalef's subset. Report kappa, the paired denominator and each rater's positive and negative counts. Report dominant-class exact agreement on pairs with two named dominants.
2. Require at least five paired positives and five paired negatives per rater per class to interpret kappa. Undefined kappa or insufficient paired support yields **INCONCLUSIVE (labelling reliability)** before scoring. For every supported class with original kappa below 0.60, Sam and Aalef jointly review only that class's chips where their original binary calls differ. They agree final labels on those chips and write a short class-specific rule clarification. Keep the full original sheets private during review. Both raters remain blind to model outputs, maps and priors.
3. Sam applies each clarification across **all** his usable chips for that class, including the reviewed chips, where the agreed calls are retained. Other classes and chip exclusion flags stay fixed. If a changed presence label makes the original dominant inconsistent, clear that dominant cell. Aalef records the agreed calls on the reviewed pairs. The original kappa remains the estimate of independent agreement. After adjudication the class is eligible to be scored subject to the final support floor.
4. Store the resulting sheets and clarification log in `labels/india-gate/v2/` without overwriting v1. If no class requires adjudication, use v1. The log records the reviewed IDs, final agreed labels and the clarification for each affected class. Report the original kappa, the post-adjudication labels in the private evidence, the clarification and the count of Sam's changed presence labels per class, comparing v1 with v2 across all assigned chips. Validate and hash the final scoring sheets before running the model.

## Metrics and comparators

- **Primary:** pooled unweighted mean of five per-class average precision values (non-interpolated AP, as in `ben.landcover.macro_map`). For each class use the included rows with `0` or `1` in Sam’s final sheet. Report AP and support for every scored class. Require at least 10 positives and 10 negatives per class on the pooled set to issue a verdict. Regional AP is descriptive and shown only for classes with both outcomes and at least 10 positives.
- **Trivial baseline:** for each class assign its observed frequency among the same known Sam labels as a constant score to every eligible chip. Under the repo's tied-score AP, AP equals prevalence. Use this as a no-image comparator. Recompute prevalence within each paired bootstrap draw.
- **WorldCover reference:** align ESA WorldCover 2021 v200 to each chip by nearest neighbour. Presence at >=5% of the full chip for codes trees 10/95, shrub_grass 20/30, cropland 40, built 50, water 80. On Sam-known rows with full map coverage, report coverage and per-class binary agreement, kappa and AP against Sam using map fractions as scores. Note the time/legend mismatch and treat this as map agreement. Report two reference lines alongside the new mAP: **0.65** and the earlier India S2 WorldCover-based mAP of **0.576** (0.5759 in the source). Both are descriptive. [India S2 WorldCover results](../plan/RESULTS.md#1b-mode-s2-coarse-class-map-on-worldcover) · [T13b scoring protocol](../hypotheses/T13b.md) · [AP baseline implementation](../../ben/transfer.py) · [G4 results](https://github.com/sohamsssssssssssssssss/sih2026/blob/2ed45bdfadd9c5767ecd6f78a9b6fbca3ad980c4/results/landcover-india-promotion/attempt3/REPORT.md#attempt-3-scored-results-24-nov-2026)
- **Uncertainty:** resample seven whole regions with replacement for 2,000 paired draws (NumPy `default_rng(17)`), keeping all eligible rows from each sampled region and the five fixed classes. Drop draws lacking either outcome for any class. Report retained draws and two-sided percentile 95% intervals for mAP and the paired model-minus-prior delta. With seven regions, report the limited precision of between-region inference.

## Pass, fail and scored once

Before scoring, require at least 30 unexcluded chips in each of the seven regions, the original agreement support described above, completed adjudication for all triggered classes, and at least ten positives and ten negatives per class in Sam's final included rows. Missing coverage, reliability, adjudication or class support yields **INCONCLUSIVE** before scoring.

For an evaluable cohort, **PASS** iff the paired percentile 95% lower bound of (model mAP − class-frequency-prior mAP) is strictly above zero and at least 95% of the 2,000 paired bootstrap draws are defined. Fewer than 95% defined draws yields **INCONCLUSIVE**. With enough defined draws, a lower bound at or below zero yields **FAIL**. Any missing model output on the frozen analysis set invalidates the scoring run.

### Pinned checkpoint and scoring paths

- **Deployed Europe S2 checkpoint:** `/Users/soham/ben-work/transfer-run-1/ben-landcover-s2-checkpoint.pt`. SHA-256 `703824bb60e4d61477897f94969bf1abdbbf7621a6149a7f7b56e2c4eb6c85fa`. The deployed and gate worktrees resolve the same file through the `checkpoints.s2` entry in [configs/landcover.json](../../configs/landcover.json).
- **Preprocessing:** `backend/fresh_scenes.py` (`_needs_boa_offset`, `_read_band`) defines the aligned reflectance window and offset handling. Use `ben/landcover.py` (`make_batch`) for conversion by the stored S2 scale (1/10000) and normalization by the pinned checkpoint's stored band means and standard deviations. [Window and reflectance code](../../backend/fresh_scenes.py) · [Model preprocessing](../../ben/landcover.py)
- **Scoring:** use the shipped `core/tools/landcover.py` (`LandcoverTool.run`, `s2` mode) raw `value["scores"]`, the sigmoid of the maximum BEN member logit per class. Use the non-interpolated `average_precision_score` definition in `ben/landcover.py` (`macro_map`) on each class's known rows, then take the unweighted mean. The paired region bootstrap and baseline are defined above. These existing code paths are pinned to repository commit `610b1037c5fe403c4deb5ddda7d9daf477271cea` and are unchanged in the seal. [Raw score implementation](../../core/tools/landcover.py) · [AP implementation](../../ben/landcover.py)

Verify the sealed commit, both coordinate-file hashes and the checkpoint hash. Before the single model run, lock the imagery provenance, chip hashes, original labels and any adjudicated labels and log. Once the final analysis set is frozen, run the pinned S2 checkpoint once per included chip, preserve its raw predictions and compute the registered metrics from that saved file. The registered adjudication is the only label revision between independent submission and the final lock. No rule, model, threshold, seed or cohort changes after chip viewing. Report a scoring failure with its error and partial counts. A new attempt requires a new sealed gate and fresh cohort.

Report the verdict or stop reason, sealed commit and hashes, per-region flow counts by exclusion reason, source dates and item IDs, eligible/unknown/positive counts, original agreement and adjudication details, every scored class's AP, mAP, priors, paired intervals and WorldCover coverage/agreement. Publish aggregate evidence and hashes. Keep images and individual labels in the ignored project directories, including both label versions. The committed cohort files contain only coordinates and assigned IDs.

## Run the offline tools

Use the main repo's `.venv/bin/python` from this worktree. Use the committed manifests to create the independent sheets. Keep both versions of the filled sheets and the adjudication log under `labels/india-gate/`.

```sh
PY=~/sih2026-integ/.venv/bin/python
MANIFEST=docs/india-gate/chip-centres-v2.json
SUBSET=docs/india-gate/aalef-subset-v2.json
"$PY" -m tools.india_gate.sheet create sam "$MANIFEST" labels/india-gate/v1/sam.csv
"$PY" -m tools.india_gate.sheet create aalef "$SUBSET" labels/india-gate/v1/aalef.csv
"$PY" -m tools.india_gate.agree "$MANIFEST" "$SUBSET" labels/india-gate/v1/sam.csv labels/india-gate/v1/aalef.csv
```

Run the agreement command only after both v1 submissions are locked. Fetching and rendering remain guarded stubs in these offline tools.

## Diff summary against v1

Every changed line, as a zero-context diff of v1 and v2 (this section excluded). The seal commit later replaces the draft marker with the `SEALED:` line.

````diff
--- v1
+++ v2
@@ -1 +1 @@
-# India land-cover gate
+# India land-cover gate v2
@@ -3 +3,3 @@
-SEALED: 2026-12-19 by Soham. No chip built or viewed, model not run, at time of sealing.
+**DRAFT -- not sealed**
+
+Supersedes v1 after coverage failure; see [V1-OUTCOME.md](../india-gate/V1-OUTCOME.md); v1 unchanged. Claims scope: results exclude high-altitude/snow terrain (Leh is dropped).
@@ -18 +19,0 @@
-| Leh | Ladakh | [77.40, 34.01, 77.80, 34.28] | Cold desert, valley irrigation and sparse vegetation |
@@ -50 +51 @@
-Sample 40 centres per region, 320 total, with a usable minimum of 30 per region. With 320 independent chips, a worst-case binomial prevalence interval has a rough 95% half-width of 5.5 percentage points. The corresponding half-widths are 15.5 points at 40 per region and 11 points for raw agreement at 80 paired chips. These are planning bounds for proportions. AP and kappa precision will depend on class prevalence, exclusions and clustering. Do not claim per-region power or national coverage.
+Sample 40 centres per region, 280 total across seven regions, with a usable minimum of 30 per region. v2 is the v1 centres and v1 assigned subset with every Leh ID removed; nothing is redrawn, reselected or filtered chip by chip. With 280 independent chips, a worst-case binomial prevalence interval has a rough 95% half-width of 5.9 percentage points. The corresponding half-widths are 15.5 points at 40 per region and 11.6 points for raw agreement at 71 paired chips. These are planning bounds for proportions. AP and kappa precision will depend on class prevalence, exclusions and clustering. Do not claim per-region power or national coverage.
@@ -58,2 +59,3 @@
-| [chip-centres.json](../india-gate/chip-centres.json) | 320 centres, 40 in each region | `326f4bd0b6fd302c5d27b0ee674d361c4efeabe7ff8e4abf9a526852818fff9d` |
-| [aalef-subset.json](../india-gate/aalef-subset.json) | 80 assigned chip IDs | `707179c4948f5e3e19aa2a4a1f53ba55e30a4b877bd2c57bdcd4b57bd361fd6d` |
+| [chip-centres-v2.json](../india-gate/chip-centres-v2.json) | 280 centres, 40 in each of 7 regions | `669f2e3c862dcbb597b988550db4a3a20d103ed1beb8f400f38832db2a61a5c4` |
+| [aalef-subset-v2.json](../india-gate/aalef-subset-v2.json) | 71 assigned chip IDs (v1 subset minus 9 Leh IDs) | `ee331b013787709edb5f3dd846c0ec10523af70514a94da07a70fe91a66ac08a` |
+| `data/india-gate/build_manifest.csv` (local, not in git) | Frozen chip set: its non-Leh rows, 253 `ok` of 280 | `c83232fa73024671749fbbccfb68a6797fe7dbc86ca6eeb7885cb720792aeed7` |
@@ -69 +71 @@
-Sam (`sam`) labels all available chips. Aalef (`aalef`) labels only the 80 assigned IDs and works independently through the initial submission. Each rater receives only their assigned preview pairs, sheet and instructions via a private link. Use a separate private submission route. If Sam collects both sheets, he submits his own before opening Aalef's. Withhold model outputs, WorldCover maps and class priors from both raters. No chip-specific discussion or AI interpretation before both sheets are locked.
+Sam (`sam`) labels all available chips. Aalef (`aalef`) labels only the 71 assigned IDs and works independently through the initial submission. Each rater receives only their assigned preview pairs, sheet and instructions via a private link. Use a separate private submission route. If Sam collects both sheets, he submits his own before opening Aalef's. Withhold model outputs, WorldCover maps and class priors from both raters. No chip-specific discussion or AI interpretation before both sheets are locked.
@@ -85 +87 @@
-- **Uncertainty:** resample eight whole regions with replacement for 2,000 paired draws (NumPy `default_rng(17)`), keeping all eligible rows from each sampled region and the five fixed classes. Drop draws lacking either outcome for any class. Report retained draws and two-sided percentile 95% intervals for mAP and the paired model-minus-prior delta. With eight regions, report the limited precision of between-region inference.
+- **Uncertainty:** resample seven whole regions with replacement for 2,000 paired draws (NumPy `default_rng(17)`), keeping all eligible rows from each sampled region and the five fixed classes. Drop draws lacking either outcome for any class. Report retained draws and two-sided percentile 95% intervals for mAP and the paired model-minus-prior delta. With seven regions, report the limited precision of between-region inference.
@@ -89 +91 @@
-Before scoring, require at least 30 unexcluded chips in each of the eight regions, the original agreement support described above, completed adjudication for all triggered classes, and at least ten positives and ten negatives per class in Sam's final included rows. Missing coverage, reliability, adjudication or class support yields **INCONCLUSIVE** before scoring.
+Before scoring, require at least 30 unexcluded chips in each of the seven regions, the original agreement support described above, completed adjudication for all triggered classes, and at least ten positives and ten negatives per class in Sam's final included rows. Missing coverage, reliability, adjudication or class support yields **INCONCLUSIVE** before scoring.
@@ -109,2 +111,2 @@
-MANIFEST=docs/india-gate/chip-centres.json
-SUBSET=docs/india-gate/aalef-subset.json
+MANIFEST=docs/india-gate/chip-centres-v2.json
+SUBSET=docs/india-gate/aalef-subset-v2.json
````
