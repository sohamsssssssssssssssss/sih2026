# FLOOD-UNSEEN-V1: DRAFT, NOT SEALED

**Nothing here is registered.** No data has been downloaded and nothing scored. Every number and
rule marked **(P)** is a proposal for Sam to decide. Sealing means: Sam settles the open items,
this header is replaced, and the file is committed with the scorer before any raster is fetched.

No outcome changes the recorded T07c **FAIL** (India-test IoU 0.6313 against 0.65).

## 1. Claim tested

The existing radar open-water tool, unchanged, maps water on flood events that played no part in
building or checking it. This says nothing about India: the cohort has no Indian event. It does
not test flood-versus-permanent water, which the tool does not attempt.

## Prior evidence

Derived from the saved T07c results ([breakdown](../../outputs/T07c-flood-by-event.md)), not a new
test: the unweighted mean of the 11 per-event water IoUs is **0.427**, and only Mekong (0.770) is
at or above 0.65. At the proposed bar, FAIL is the likely outcome. This is a different cohort,
sensor processing and labelling, so it is not a prediction.

## 2. Frozen tool

| File | SHA-256 |
|---|---|
| `core/tools/flood_otsu.py` | `36a870404f9a4df86df843c45874a6353c593fa5a2f55a660b58cc456f3555ef` |
| `models/change/sar_water.py` | `b9d23a64347bde0b40b1a9f84b87b9c6d8cbe92eb9ec1dbca38b15dfe28a5a5b` |

One Otsu threshold on finite VH in dB, 256 bins, 0.1/99.9 percentile clipping, clamped to
[-26, -14] dB; water is VH < threshold; non-finite is dry. No tuning, morphology or retry.

## 3. Cohort

- Dataset: `links-ads/geoid-flood`, revision `5952ee373f64fdb2a8f45705d78e78d44a62afcd`,
  tree `geoid-flood-heldout`, layers `s1grd` (post-event only), `label`, `validity`. CC BY 4.0. **(P)**
- All 9 events and all 1,301 tiles: EMSR857, 858, 861, 864, 865, 866, 868, 870, 871. No event or
  tile is chosen or dropped by looking at images, labels or results. **(P)**
- Before scoring, record the SHA-256 of every file used and check it against the dataset's
  `SHA256SUMS`.
- EMSR861 and EMSR864 share 3 post-event scenes and overlapping ground, so they count as **one
  unit** (IoU pooled over both) in the primary metric and bootstrap **(P)**. That gives 8 units.
  "Event" in sections 7, 9 and 10 means these units.
- An event counts towards the primary metric only if it has at least **10,000** labelled water
  pixels **(P)**. This is applied by the scorer, mechanically. Excluded events are still reported.

## 4. Preprocessing

- Input is band `VH`, linear sigma0. `vh_db = 10*log10(vh)`. Values <= 0, NaN or infinite become
  NaN, so the tool predicts dry; where the label is valid they stay in the denominator.
- Label-free range check: each event's median finite VH must lie in [-30, -5] dB **(P)**.
  Otherwise stop: INCONCLUSIVE.
- No resampling and no speckle filtering by us.
- Open: the dataset does not document its GRD processing chain. Sealing with that unknown is a
  decision for Sam. **(P: accept and record it.)**

## 5. Threshold pooling scope

One threshold per **event-AoI and post-event acquisition date**, over all its tiles, imagery only
**(P)**. This is the closest match to one supplied scene in Ask.

This differs from T07c, which pooled per event: the Sen1Floods11 metadata gives one S1 date per
event. Here one event covers up to 24 AoIs and 10 acquisition dates (EMSR861), so a per-event
threshold would mix dates and viewing geometry. The choices are per event, per event-AoI, or per
AoI and date. Per-event and per-tile figures are reported too, descriptively.

## 6. Labels

Water = `1` (permanent) or `2` (flooded). Dry = `0`. Ignore `255`, and any pixel where
`validity` is 0.

Limits to print with every result: the delineations are SAR-prioritised, so labels are not
independent of radar appearance; permanent water comes from a model; delineation minus image
time has median 0.49 days, range -2.55 to +5.55 days.

## 7. Metrics

- **Primary (P):** mean over qualifying events of each event's pooled water IoU,
  `TP/(TP+FP+FN)`. Every event weighs the same, so one large flood cannot carry the result.
- Also reported: all metrics on tiles with a delineation-to-image gap of at most 1 day **(P)**
  (1,046 tiles; chosen from catalogue metadata only, so label-blind); pooled-pixel IoU over all events; per-event IoU, precision, recall, tile count,
  water pixels and threshold; recall on flooded pixels (class 2) alone; per-event and per-tile threshold IoU.
- A zero denominator is "undefined", never 0 or 1.
- A tool error on an event scores that event as all dry, and is counted and reported.

## 8. Baselines (reported, not part of the verdict)

| Baseline | Definition |
|---|---|
| Per-tile Otsu | same helper, no clamp, over all finite VH in the tile (not T07c's B2, which used label-valid pixels) |
| Fixed threshold | water where VH < **-20 dB (P)** |
| All water | every valid pixel is water |

T07c's B1 (the Sen1Floods11 shipped mask) does not exist here.

## 9. Intervals

95% percentile bootstrap that resamples **events** with replacement, 2,000 resamples, seed 17
**(P)**. With at most 8 events this is wide and rough; it is not a chip bootstrap.

## 10. Verdict

Apply in this order. The first rule that matches decides. All comparisons use unrounded values.

1. **INCONCLUSIVE** if any hash or range check fails, fewer than **6** events qualify **(P)**, or
   the primary metric is undefined.
2. **FAIL** if the primary IoU is below **0.65** **(P, the T07c bar)**.
3. **PASS** if the lower interval bound is at least **0.50** **(P)**.
4. Otherwise **INCONCLUSIVE**.

Exactly 0.65 and exactly 0.50 count as meeting the bar. A PASS is for this cohort only and does
not by itself change `flood-otsu` from `experimental_unvalidated`; that is Sam's call.

## 11. Scored once

- The scorer is committed with tests on made-up arrays before the data is fetched, and its
  SHA-256 goes in this file at sealing.
- It writes a lock file before reading any label, and refuses to run if the lock or a report
  exists.
- If it crashes before computing any metric, one rerun is allowed, with the crash recorded. Once
  any metric has been computed, there is no rerun.
- Failures stay on record. A different method needs a new gate on different events.

## Open decisions before sealing

1. Run it at all? A one-shot test of the unchanged tool at 0.65 will probably FAIL (see Prior
   evidence).
2. Cohort: GEOID held-out (proposed); GEOID main tree minus EMSR205, 314 and 388 (far more events,
   larger download, no India, Bangladesh or Nepal event); or Kuro Siwo test events (hand labels
   drawn by experts, no per-event download).
3. Pooling scope (section 5).
4. The bar, the interval floor, the minimum units and the water-pixel floor.
5. Whether to seal with the GRD processing chain undocumented.
6. Whether permanent water stays in the target (proposed: yes, the tool maps all open water).
7. Whether EMSR861 and 864 are merged (proposed: yes).
