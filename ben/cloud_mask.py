"""FUSION-V1 simulated cloud masks (docs/gates/FUSION-V1.md section 2). Its file hash is recorded in results."""
import hashlib

import numpy as np
from scipy.ndimage import gaussian_filter

SIZE = 120
PIXELS = SIZE * SIZE
SIGMA = 10
FILL_DN = 6000  # B02, B03, B04, B08 raw digital number
EVAL_SEED = 17
LEVELS = (0, 25, 50, 75)
TRAIN_MAX_COVERAGE = 0.75


def ranks(noise):
    """(n, 120, 120) white noise -> per-pixel rank of the smoothed field, 0 = highest, ties to lower flat index."""
    field = gaussian_filter(noise, sigma=(0, SIGMA, SIGMA), mode="reflect").reshape(len(noise), PIXELS)
    order = np.argsort(-field, axis=1, kind="stable")
    out = np.empty((len(noise), PIXELS), np.uint16)
    np.put_along_axis(out, order, np.arange(PIXELS, dtype=np.uint16)[None], axis=1)
    return out.reshape(len(noise), SIZE, SIZE)


def patch_ranks(patch_ids):
    """Evaluation masks: depend only on (seed 17, patch id)."""
    out = np.empty((len(patch_ids), SIZE, SIZE), np.uint16)
    for i, patch_id in enumerate(patch_ids):
        digest = hashlib.sha256(patch_id.encode()).digest()
        rng = np.random.default_rng([EVAL_SEED, int.from_bytes(digest[:8], "big")])
        out[i] = ranks(rng.standard_normal((1, SIZE, SIZE)))[0]
    return out


def mask(rank, coverage):
    """Cloudy pixels at `coverage` (fraction, scalar or one per patch). Masks from one rank map are nested."""
    count = np.rint(np.asarray(coverage) * PIXELS).astype(np.int64)
    return rank < count.reshape(count.shape + (1, 1))


def train_masks(rng, n):
    """A fresh field and a coverage uniform in 0-75% for each of n samples."""
    rank = ranks(rng.standard_normal((n, SIZE, SIZE)))
    return mask(rank, rng.uniform(0, TRAIN_MAX_COVERAGE, n))


def apply(s2_dn, cloudy):
    """Write the fill into raw S2 (n, bands, 120, 120), before any scaling or normalisation."""
    return np.where(cloudy[:, None], s2_dn.dtype.type(FILL_DN), s2_dn)
