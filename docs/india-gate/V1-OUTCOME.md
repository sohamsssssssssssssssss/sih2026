# India land-cover gate v1 outcome

**Verdict: INCONCLUSIVE (coverage).** Gate v1 ([INDIA-LANDCOVER-GATE.md](../gates/INDIA-LANDCOVER-GATE.md), sealed at commit c8be3ac) requires at least 30 unexcluded chips in each of its eight regions before scoring. Leh has 28. The model was not scored.

## Build coverage

| Region | ok | excluded | centres |
|---|---|---|---|
| bengaluru | 33 | 7 | 40 |
| dhanbad | 34 | 6 | 40 |
| kanpur | 37 | 3 | 40 |
| leh | 28 | 12 | 40 |
| loktak | 35 | 5 | 40 |
| rameswaram | 37 | 3 | 40 |
| satpura | 39 | 1 | 40 |
| visakhapatnam | 38 | 2 | 40 |
| **Total** | 281 | 39 | 320 |

## Leh exclusions

Chip level: 12 of 12 excluded centres recorded "no eligible scene".

Candidate-scene level, across those centres (one centre rejects many scenes, so do not add these to the chip counts):

| Rejection reason | Rejected candidate scenes |
|---|---|
| chip SCL bad fraction above threshold | 220 |
| reflectance window lacks finite float32 pixels | 36 |
| chip extends outside region bbox | 23 |

The SCL bad fraction is the union of cloud, shadow, snow and invalid pixels. The build manifest does not separate them.

## State when v2 was decided

The decision to write v2 was based only on the build coverage counts above. At that time no chip had been viewed, no label had been made and the model had not been run.

## Frozen build record

`data/india-gate/build_manifest.csv` (local, not in git), SHA-256 `c83232fa73024671749fbbccfb68a6797fe7dbc86ca6eeb7885cb720792aeed7`.
