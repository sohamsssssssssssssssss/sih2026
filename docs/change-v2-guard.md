# CHANGE-V2 radiometric consistency guard

A refusal rule in front of the `change_v2` route (`core/change_guard.py`, called from `backend/ask_service.py`). It does not change the model, the checkpoint or any gate result.

## Why

The CHANGE-V2 gate never tested a brightness offset between the two dates. Measured on OSCD test city Dubai (`.venv/bin/python`, shipped checkpoint, constant DN offset added to the second date):

| Offset | Change flagged, real pair | Change flagged, identical pair |
| ---: | ---: | ---: |
| 0 | 10.5% | 0.0% |
| 100 DN | 11.0% | 0.0% |
| 300 DN | 15.8% | 0.0% |
| 1000 DN | 54.5% | 35.4% |

On the offline Ludhiana backups (same acquisition, v1 from before the Sentinel-2 +1000 offset fix) the route answered 96.1% changed.

## Rule

Run before the model. Either rule refuses; the answer is the refusal text and no map.

1. **Processing metadata.** If both scenes carry `collection`, `processing_baseline`, `product_level` or `boa_offset_applied` and any shared key differs, refuse. Live-fetched scenes currently record only `collection`; uploads record none, so this rule rarely fires today.
2. **Band medians.** Per band (B02 B03 B04 B08), median of finite pixels in the second scene minus the first. If the absolute difference exceeds **300 DN** in any band, refuse.

Refusal text: "Refused: the two scenes differ in overall brightness (band X differs by N DN), which this change model misreads as change. Use two scenes from the same product and processing baseline." (the metadata rule names the differing key instead).

The 300 DN limit is the largest offset in the table above that gave only modest inflation (+100 and +300 DN). It was fixed from those measurements and was not tuned on any demo pair, including Ludhiana.

The trace records a `radiometric_guard` gate event with the per-band median differences, which rule fired (or none) and the limit.

## Limits

- It catches **global** offsets only. Seasonal change, atmospheric differences, haze, sun angle and sensor differences that do not move the median by 300 DN pass the guard and may still be misread as change.
- It can **refuse real large changes**: a scene pair where most of the area really changed (flooding, a new large development, burn scars) can shift a band median by more than 300 DN.
- 300 DN is a fixed engineering limit, not a validated accuracy threshold. The change model stays `experimental_unvalidated`.
