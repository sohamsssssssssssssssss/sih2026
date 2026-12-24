# Labelled Sentinel-1 flood datasets for an unseen test of the radar water tool

Checked 24 Dec 2026. Only READMEs, dataset cards, catalogue files and AOI outlines were
downloaded. No image or label raster was downloaded or opened, and nothing was scored.

## Recommendation

**GEOID-Flood v1.1, held-out tree only (EMSR857-871), Sentinel-1 GRD.** Licence
[CC BY 4.0, stated on the dataset card](https://huggingface.co/datasets/links-ads/geoid-flood);
not gated. Pinned revision `5952ee373f64fdb2a8f45705d78e78d44a62afcd` (tag `v1.1`).

- 9 events, 71 event-AoIs, 1,301 tiles of 1024x1024 at 10 m, January to April 2026.
- Its own `s1grd` and `s1rtc` shards are 9.7 GB each. One of them plus labels is about 10 GB.
  Single tiles can be fetched by byte range.
- Linear sigma0 VV/VH; `10*log10` gives the dB the tool takes.
- Labels have separate permanent water (1), flooded (2), background (0) and ignore (255).
- No footprint intersects a Sen1Floods11 event or a project AOI. The last Sen1Floods11 date is
  September 2019 and the latest project event is 2024.
- **The 9 events are not 9 independent floods.** EMSR861 and EMSR864 share 3 post-event S1 scenes,
  and 69 EMSR861 tiles intersect EMSR864 tiles. No other pair shares ground or scenes. Counted as
  one unit, there are 8.

Main limits: no Indian event; labels are Copernicus EMS delineations (SAR prioritised) with
manual correction, so not independent of SAR appearance; the permanent-water class comes from a
model, not hand labelling; the dataset is new (v1.1, November 2026).

Label-to-image time gap in the held-out catalogue (delineation time minus post-event S1 time):
median 0.49 days, from -2.55 to +5.55 days; 1,046 of 1,301 tiles (8 events) are within 1 day.
The dataset's paper warns that small gaps misalign labels.

The label-method statements here come from an automated summary of the arXiv paper, which
describes v1.0; the recommended data is v1.1.

A third option is the GEOID main tree minus the three overlapping activations: many more events,
a larger download. Its catalogue has no India, Bangladesh or Nepal event.

## Comparison

| | GEOID-Flood | Kuro Siwo | MMFlood |
|---|---|---|---|
| Events | 219 (210 main tree, 9 held-out) | 43 | 95 |
| Years | 2016-2026 | 2015-2022 | 2014-2021 |
| Label method | CEMS delineations, SAR prioritised, manually checked | SAR experts photointerpreting the same GRD images, started from CEMS shapefiles where present | Copernicus EMS flood polygons, rasterised |
| Permanent water | Own class, model-derived | Own class, hand annotated | Separate OSM layer, may be missing |
| S1 units | linear sigma0 | linear sigma0 (from the SNAP graph) | linear (from code); sigma0 or gamma0 **not verified** |
| Processing | GRD chain **not verified** | orbit, noise, calibration, Lee Sigma 3x3 speckle filter, SRTM terrain correction, 10 m | IW GRD, 20 m per Zenodo; chain **not verified** |
| Size | 329 GB; held-out GRD about 10 GB | about 1 TB GeoTIFF tars on Hugging Face (GRD and SLC) | 11.3 GB zip |
| Per-event download | yes (tile byte ranges) | not offered | not offered |
| Data licence | CC BY 4.0 | CC BY ([repo README](https://github.com/Orion-AI-Lab/KuroSiwo#license), [HF card: CC BY 4.0](https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-GeoTIFFs)) | CC BY 4.0 on [Zenodo](https://zenodo.org/records/6534637); HF mirror card says MIT |

Kuro Siwo licence conflict: the repository `LICENSE` file is MIT (it covers "Software"), and the
paper says MIT; the README and dataset cards say the dataset is CC BY.

## Overlap with Sen1Floods11 and project events

Rule: footprints intersect **and** dates are within 30 days. Compared against the 11 hand-labelled
Sen1Floods11 events plus weakly labelled Colombia (boxes and S1 dates from its
`event-metadata.geojson`), and the project's `kosi-2024`, `silchar-2022`, `kerala-2018-periyar`.
Boxes are bounding boxes, so this errs towards reporting overlap.

| Dataset | Overlap | Same area, other date (not overlap) |
|---|---|---|
| GEOID held-out | none | none |
| GEOID main tree | EMSR205 Sri-Lanka, EMSR314 Nigeria, EMSR388 Spain | EMSR422, 569, 773 Spain; 470 Ghana; 799 Bolivia; 838 Pakistan; 851 Sri-Lanka |
| Kuro Siwo | EMSR205 Sri Lanka (6 days) | 1111009 Pakistan; 470 Togo (Ghana box); 1111007 Nepal (covers the Kosi AOI, 2019) |
| MMFlood (**centroids only, within 1 degree**) | EMSR314 Nigeria, EMSR388 Spain | EMSR470 Togo; EMSR399 Vietnam (Cambodia box) |

MMFlood publishes no footprints in its metadata file, so its overlap check is **not verified**
beyond centroids.

## Not verified

- GEOID GRD processing chain (terrain correction, noise removal, speckle filtering).
- GEOID: the card calls `s1rtc` sigma0, while the paper calls the RTC pipeline it uses
  terrain-flattened gamma0. This is why the draft gate uses `s1grd`.
- Which sensor each CEMS delineation came from, per event.
- Water pixel counts per event (that needs the labels).
- The MMFlood paper itself (the repository site refused the fetch).

## Sources

[GEOID-Flood card](https://huggingface.co/datasets/links-ads/geoid-flood),
[code](https://github.com/links-ads/geoid-flood), [paper](https://arxiv.org/html/2608.02315);
[Kuro Siwo repo](https://github.com/Orion-AI-Lab/KuroSiwo),
[annotations](https://github.com/Orion-AI-Lab/KuroSiwo-annotations),
[paper](https://arxiv.org/html/2311.12056v3);
[MMFlood repo](https://github.com/edornd/mmflood), [Zenodo](https://zenodo.org/records/6534637),
[IEEE DataPort](https://ieee-dataport.org/documents/mmflood-multimodal-dataset-flood-delineation-satellite-imagery).

## Event lists

### GEOID-Flood held-out tree (the recommended cohort)

| Activation | Countries | Event date | Post-event S1 dates | AoIs | Tiles |
|---|---|---|---|---:|---:|
| EMSR857 | Mozambique, South Africa | 2026-01-10 | 2026-01-16 to 2026-01-28 | 12 | 208 |
| EMSR858 | Italy | 2026-01-20 | 2026-01-23 to 2026-01-24 | 4 | 10 |
| EMSR861 | Portugal, Spain | 2026-01-28 | 2026-01-28 to 2026-02-15 | 24 | 580 |
| EMSR864 | Portugal | 2026-02-03 | 2026-02-07 to 2026-02-26 | 16 | 157 |
| EMSR865 | Colombia | 2026-01-26 | 2026-02-01 to 2026-02-02 | 1 | 51 |
| EMSR866 | France | 2026-02-12 | 2026-02-12 to 2026-02-13 | 4 | 191 |
| EMSR868 | Greece | 2026-02-18 | 2026-02-19 to 2026-02-19 | 2 | 31 |
| EMSR870 | Ecuador | 2026-03-02 | 2026-03-03 to 2026-03-15 | 4 | 31 |
| EMSR871 | Italy | 2026-03-31 | 2026-04-01 to 2026-04-03 | 4 | 42 |

### Kuro Siwo (43 annotated events; date is the catalogue `ref_date`)

| Act id | Place | Date | Benchmark split |
|---:|---|---|---|
| 118 | Spain | 2015-02-02 |  |
| 130 | Myanmar | 2015-08-01 |  |
| 147 | Cumbria | 2015-12-05 |  |
| 174 | Skopje | 2016-08-06 |  |
| 205 | SriLanka | 2017-05-24 | test |
| 267 | Lithuania | 2018-01-31 |  |
| 273 | Albania | 2018-03-10 |  |
| 275 | Croatia | 2018-03-21 |  |
| 277 | Greece | 2018-03-27 | test |
| 279 | Spain | 2018-04-12 |  |
| 321 | Honduras | 2018-10-06 | test |
| 324 | France | 2018-10-15 |  |
| 411 | France | 2019-11-23 | test |
| 417 | Portugal | 2019-12-19 |  |
| 421 | France | 2020-01-22 |  |
| 427 | Sweden | 2020-02-18 |  |
| 437 | France | 2020-05-10 |  |
| 445 | Romania | 2020-06-26 | test |
| 470 | Togo | 2020-10-05 |  |
| 492 | France | 2021-01-01 |  |
| 496 | Italy | 2021-01-26 |  |
| 497 | Germany | 2021-02-01 |  |
| 498 | France | 2021-02-02 |  |
| 502 | Ireland | 2021-02-23 |  |
| 518 | Belgium | 2021-07-14 |  |
| 520 | Netherlands | 2021-07-16 |  |
| 554 | Australia | 2021-11-30 |  |
| 555 | Spain | 2021-12-10 |  |
| 559 | Madagascar | 2022-01-25 |  |
| 561 | Malawi | 2022-01-24 | test |
| 562 | Australia | 2022-01-29 | test |
| 567 | Australia | 2022-02-26 |  |
| 1111002 | Cameroon | 2020-09-14 | test |
| 1111003 | Djibouti | 2019-11-26 |  |
| 1111004 | USA | 2017-08-28 |  |
| 1111005 | Madagascar | 2020-01-25 |  |
| 1111006 | Madagascar | 2020-01-30 |  |
| 1111007 | Nepal | 2019-09-17 | test |
| 1111008 | Nicaragua | 2020-08-15 |  |
| 1111009 | Pakistan | 2022-09-10 |  |
| 1111010 | Peru | 2017-03-10 |  |
| 1111011 | Philippines | 2020-11-12 |  |
| 1111013 | USA | 2017-05-03 | test |

### MMFlood (95 activations; start date and centroid from `activations.json`)

| Activation | Country | Start | Lat, lon | Split |
|---|---|---|---|---|
| EMSR107 | Slovenia | 2014-11-06 | 45.82, 14.48 | train |
| EMSR117 | Greece | 2015-02-02 | 39.32, 20.69 | train |
| EMSR118 | Spain | 2015-02-02 | 41.75, -1.05 | train |
| EMSR120 | Spain | 2015-02-27 | 41.71, -0.95 | train |
| EMSR122 | Greece | 2015-03-31 | 40.93, 23.65 | train |
| EMSR141 | Italy | 2015-10-16 | 41.05, 13.98 | test |
| EMSR147 | United Kingdom | 2015-12-05 | 54.49, -2.66 | test |
| EMSR149 | Ireland | 2015-12-08 | 53.29, -8.12 | test |
| EMSR150 | United Kingdom | 2015-12-28 | 53.90, -1.57 | train |
| EMSR151 | United Kingdom | 2016-01-11 | 54.40, -6.98 | test |
| EMSR154 | Ireland | 2016-02-05 | 53.56, -8.22 | test |
| EMSR156 | Ireland | 2016-03-08 | 53.64, -8.22 | train |
| EMSR162 | Tajikistan | 2016-05-16 | 38.51, 68.82 | test |
| EMSR165 | France | 2016-06-01 | 48.55, 2.47 | train |
| EMSR166 | Germany | 2016-06-02 | 48.35, 13.19 | test |
| EMSR167 | Belgium | 2016-06-02 | 51.05, 5.23 | test |
| EMSR184 | Australia | 2016-09-26 | -33.38, 146.82 | train |
| EMSR187 | Romania | 2016-10-12 | 45.50, 27.77 | train |
| EMSR192 | Italy | 2016-11-24 | 45.00, 8.33 | train |
| EMSR199 | Peru | 2017-03-22 | -6.23, -79.99 | train |
| EMSR203 | United States | 2017-04-29 | 36.62, -94.64 | test |
| EMSR215 | Germany | 2017-07-27 | 52.27, 10.53 | train |
| EMSR238 | Italy | 2017-09-10 | 43.61, 10.41 | val |
| EMSR258 | Albania | 2017-12-01 | 40.69, 19.61 | val |
| EMSR260 | Italy | 2017-12-12 | 44.69, 10.72 | train |
| EMSR261 | Germany | 2017-12-14 | 52.24, 10.05 | train |
| EMSR265 | France | 2018-01-23 | 48.62, 3.17 | train |
| EMSR267 | Lithuania | 2018-02-01 | 55.31, 21.40 | train |
| EMSR268 | Latvia | 2018-02-02 | 56.61, 24.17 | test |
| EMSR271 | Greece | 2018-02-26 | 39.56, 22.34 | train |
| EMSR273 | Albania | 2018-03-13 | 41.94, 19.42 | train |
| EMSR275 | Croatia | 2018-03-23 | 45.41, 16.65 | train |
| EMSR277 | Greece | 2018-03-29 | 41.27, 26.33 | train |
| EMSR279 | Spain | 2018-04-13 | 41.78, -0.98 | val |
| EMSR280 | Sweden | 2018-04-21 | 60.73, 14.70 | train |
| EMSR283 | Norway | 2018-05-10 | 60.69, 11.69 | train |
| EMSR284 | Finland, Sweden | 2018-05-15 | 66.15, 23.90 | train |
| EMSR287 | Germany | 2018-05-25 | 50.43, 12.08 | test |
| EMSR293 | Romania | 2018-06-30 | 46.43, 26.67 | train |
| EMSR314 | Nigeria | 2018-09-18 | 7.07, 6.65 | train |
| EMSR319 | Tunisia | 2018-09-29 | 36.65, 10.76 | train |
| EMSR321 | Honduras, Nicaragua | 2018-10-09 | 13.21, -87.21 | test |
| EMSR324 | France | 2018-10-15 | 43.22, 2.72 | test |
| EMSR326 | Spain | 2018-10-21 | 36.92, -4.67 | train |
| EMSR330 | Italy | 2018-10-25 | 37.43, 14.81 | test |
| EMSR332 | Italy | 2018-11-01 | 45.58, 11.85 | train |
| EMSR333 | Italy | 2018-11-04 | 37.50, 13.23 | test |
| EMSR337 | Greece | 2019-01-14 | 37.63, 21.60 | train |
| EMSR342 | Australia | 2019-02-01 | -19.93, 142.75 | val |
| EMSR358 | Bosnia and Herze... | 2019-05-14 | 45.08, 17.31 | test |
| EMSR388 | Spain | 2019-09-12 | 38.35, -0.87 | test |
| EMSR397 | Spain | 2019-10-22 | 41.60, 0.80 | train |
| EMSR399 | Vietnam | 2019-10-24 | 10.04, 105.72 | train |
| EMSR407 | United Kingdom | 2019-11-12 | 53.31, -0.67 | train |
| EMSR410 | Djibouti | 2019-11-22 | 11.58, 43.09 | train |
| EMSR411 | France | 2019-11-23 | 43.44, 6.66 | test |
| EMSR414 | Austria | 2019-11-27 | 46.66, 13.76 | val |
| EMSR416 | France | 2019-12-13 | 43.56, -1.20 | train |
| EMSR417 | Portugal | 2019-12-23 | 40.14, -8.67 | train |
| EMSR419 | Iran | 2020-01-13 | 25.81, 59.91 | train |
| EMSR421 | France | 2020-01-22 | 42.90, 2.28 | val |
| EMSR422 | Spain | 2020-01-23 | 41.24, 1.83 | train |
| EMSR424 | Madagascar | 2020-01-30 | -16.24, 47.20 | train |
| EMSR427 | Sweden | 2020-02-18 | 57.32, 13.87 | train |
| EMSR429 | Ireland | 2020-02-24 | 53.48, -8.43 | train |
| EMSR437 | France | 2020-05-10 | 43.80, -0.71 | train |
| EMSR438 | Uganda | 2020-05-15 | 0.51, 32.93 | train |
| EMSR441 | Finland | 2020-06-01 | 67.48, 25.33 | test |
| EMSR442 | Norway | 2020-06-09 | 69.87, 23.89 | train |
| EMSR444 | Ukraine | 2020-06-25 | 48.31, 24.73 | test |
| EMSR445 | Moldova, Romania, Ukraine | 2020-06-26 | 46.73, 24.90 | test |
| EMSR446 | Uganda | 2020-07-21 | 0.63, 30.78 | train |
| EMSR450 | Vietnam | 2020-08-03 | 18.66, 105.67 | train |
| EMSR456 | Nicaragua | 2020-08-24 | 14.09, -83.48 | test |
| EMSR465 | Greece | 2020-09-19 | 39.44, 22.08 | test |
| EMSR467 | France | 2020-10-03 | 43.84, 7.27 | train |
| EMSR468 | Italy | 2020-10-04 | 44.98, 8.35 | test |
| EMSR470 | Togo | 2020-10-13 | 10.35, 0.54 | test |
| EMSR471 | Slovakia | 2020-10-14 | 48.58, 17.59 | train |
| EMSR479 | Mexico | 2020-11-08 | 17.93, -92.92 | train |
| EMSR487 | Italy | 2020-12-06 | 44.68, 11.04 | train |
| EMSR492 | France | 2021-01-01 | 43.71, -1.01 | test |
| EMSR496 | Italy | 2021-01-27 | 42.42, 12.82 | test |
| EMSR497 | Germany | 2021-02-01 | 51.51, 6.56 | train |
| EMSR498 | France | 2021-02-02 | 44.96, 1.67 | test |
| EMSR501 | Albania | 2021-02-12 | 41.97, 19.41 | train |
| EMSR502 | Ireland | 2021-02-23 | 52.08, -8.50 | test |
| EMSR504 | Australia | 2021-03-20 | -31.71, 151.82 | test |
| EMSR507 | Timor-Leste | 2021-04-04 | -8.56, 125.94 | train |
| EMSR511 | Finland | 2021-05-21 | 67.60, 26.04 | test |
| EMSR514 | Guyana | 2021-06-14 | 7.31, -58.62 | test |
| EMSR517 | Germany | 2021-07-13 | 50.70, 6.91 | train |
| EMSR518 | Belgium, Netherlands | 2021-07-14 | 50.58, 5.57 | val |
| EMSR520 | Netherlands | 2021-07-15 | 51.29, 6.06 | test |
| EMSR548 | Italy | 2021-10-27 | 37.44, 14.95 | test |
