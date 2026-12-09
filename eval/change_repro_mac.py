"""Check that the app tool's change map on an OSCD test city reproduces the Kaggle per-city counts.

  .venv/bin/python -m eval.change_repro_mac --pack ~/oscd-pack --city dubai --out results/change-v2-repro/mac-city-check.json
Reference: results/change-v2-repro/results.json per_city_counts.model[city] = [tp, fp, fn] (Kaggle T4).
"""
import argparse
import json
from pathlib import Path

from change import oscd_data as D, oscd_eval as E
from core.tools.change_v2 import CHECKPOINT_SHA256, ChangeV2Tool

TOLERANCE = 0.005  # relative, per count


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pack", required=True); p.add_argument("--city", required=True); p.add_argument("--out", required=True)
    p.add_argument("--reference", default="results/change-v2-repro/results.json"); p.add_argument("--models-dir")
    a = p.parse_args(argv)
    manifest, data = D.load_pack(Path(a.pack).expanduser())
    t1, t2, y = data[a.city]
    ref = json.loads(Path(a.reference).read_text())["per_city_counts"]["model"][a.city]
    got = [int(v) for v in E.counts(ChangeV2Tool(a.models_dir).change_map(t1, t2), y)]
    rel = [abs(g - r) / max(r, 1) for g, r in zip(got, ref)]
    result = {"city": a.city, "split": manifest["cities"][a.city]["split"], "mac_tp_fp_fn": got, "kaggle_tp_fp_fn": ref,
              "relative_diff": rel, "tolerance": TOLERANCE, "passed": all(r <= TOLERANCE for r in rel),
              "checkpoint_sha256": CHECKPOINT_SHA256, "pack_manifest_sha256": D.sha256_file(Path(a.pack).expanduser() / "MANIFEST.json")}
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
