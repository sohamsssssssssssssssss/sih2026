"""Radiometric consistency guard for the CHANGE-V2 route (docs/change-v2-guard.md). A refusal rule, not a model change.

The change model reads a constant brightness offset between the two scenes as change. Dubai test city, offset added
to the second date: +100 DN and +300 DN gave modest inflation (10.5% -> 11.0% -> 15.8% change flagged), +1000 DN failed
(54.5%, and 35.4% on an identical pair). 300 DN is fixed from those measurements; it is not tuned on any demo pair.
"""
import numpy as np

MAX_MEDIAN_DIFF_DN = 300
BANDS = ("B02", "B03", "B04", "B08")
PROCESSING_KEYS = ("collection", "processing_baseline", "product_level", "boa_offset_applied")  # compared when both scenes carry the key
REFUSAL = ("Refused: the two scenes differ in overall brightness (band {band} differs by {diff} DN), which this change model "
           "misreads as change. Use two scenes from the same product and processing baseline.")
METADATA_REFUSAL = ("Refused: the two scenes differ in processing ({key}: {a} against {b}), which this change model "
                    "misreads as change. Use two scenes from the same product and processing baseline.")


def check(t1, t2, provenance1=None, provenance2=None):
    """{'rule': None | 'metadata' | 'median', 'median_diff_dn': {band: median_t2 - median_t1}, 'text': refusal or None}."""
    diffs = {}
    for band, a, b in zip(BANDS, t1, t2):
        a, b = (np.asarray(x, np.float64) for x in (a, b))
        diffs[band] = float(np.median(b[np.isfinite(b)]) - np.median(a[np.isfinite(a)]))
    p1, p2 = provenance1 or {}, provenance2 or {}
    for key in PROCESSING_KEYS:
        if key in p1 and key in p2 and p1[key] != p2[key]:
            return {"rule": "metadata", "key": key, "median_diff_dn": diffs,
                    "text": METADATA_REFUSAL.format(key=key, a=p1[key], b=p2[key])}
    band = max(diffs, key=lambda k: abs(diffs[k]))
    if abs(diffs[band]) > MAX_MEDIAN_DIFF_DN:
        return {"rule": "median", "key": band, "median_diff_dn": diffs, "text": REFUSAL.format(band=band, diff=round(abs(diffs[band])))}
    return {"rule": None, "key": None, "median_diff_dn": diffs, "text": None}
