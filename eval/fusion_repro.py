"""Reproduce FUSION-V1 late-fusion mAP through the app's tool code on a fixed 500-patch BigEarthNet test subset.

  .venv/bin/python -m eval.fusion_repro --pack ~/ben-work/pack --raw-dir DIR_WITH_test_*.npy --out results/fusion-v1-wiring/repro.json

Subset: 500 of the 6,000 test patches, default_rng(17).choice, sorted. Reference: the stored FUSION-V1 test logits
(test_late_{0,75}.npy) on the same subset. Live: the app tool's checkpoints, ben.fusion.predict and the gate's mask generator.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ben import cloud_mask, fusion, landcover
from core.tools.fusion_landcover import CHECKPOINT_SHA256, FusionLandcoverTool

N, SEED, TOLERANCE, LEVELS = 500, 17, 0.02, (0, 75)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pack", required=True); p.add_argument("--raw-dir", required=True); p.add_argument("--out", required=True)
    p.add_argument("--models-dir")
    a = p.parse_args(argv)
    pack, raw = Path(a.pack).expanduser(), Path(a.raw_dir).expanduser()
    manifest_sha = landcover.verify_manifest(pack)
    arrays, labels, _, _, sel = landcover.load_pack(pack, "s1s2")
    te = np.load(raw / "test_idx.npy")
    y_all = np.load(raw / "test_labels.npy").astype(np.float32)
    assert (labels[te] == y_all).all(), "stored test labels do not match the pack"
    sub = np.sort(np.random.default_rng(SEED).choice(len(te), N, replace=False))
    idx, y = te[sub], y_all[sub]
    rank = cloud_mask.patch_ranks(sel.patch_id.to_numpy()[idx])
    models, stats, _, _ = FusionLandcoverTool(a.models_dir)._load("s1s2")
    device, rows = torch.device("cpu"), {}
    for level in LEVELS:
        live = fusion.late(*(fusion.predict(models[k], k, arrays, stats, idx, rank, level, device, 100) for k in ("s2", "s1")))
        stored = np.load(raw / f"test_late_{level}.npy")[sub]
        live_map, stored_map = (landcover.macro_map(y, z)[0] for z in (live, stored))
        rows[str(level)] = {"live_map": live_map, "stored_map": stored_map, "abs_diff": abs(live_map - stored_map),
                            "max_abs_logit_diff": float(np.abs(live - stored).max()), "within_tolerance": bool(abs(live_map - stored_map) <= TOLERANCE)}
    result = {"title": "FUSION-V1 late-fusion reproduction through the app tool, simulated cloud", "n_patches": N, "subset_seed": SEED,
              "tolerance": TOLERANCE, "levels": rows, "passed": all(r["within_tolerance"] for r in rows.values()),
              "checkpoint_sha256": CHECKPOINT_SHA256, "pack_manifest_sha256": manifest_sha,
              "subset_sha256": hashlib.sha256(sub.astype(np.int64).tobytes()).hexdigest(),
              "mask_generator_sha256": landcover.sha256(cloud_mask.__file__)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
