"""Apply a frozen counting gate to private prediction files."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from kaggle.build_counting_pack import digest, load_rows, require
from tools.counting_v2_manifest import V2_MANIFEST_SHA, load_eval_rows
from tools.score_grounding_v1 import draws_for, paired, positive_ci

QWEN = ("adapter-real", "adapter-shuffled", "adapter-grey", "base-qwen")
DINO = "dino-035"
ZERO = "always-0"
FILES = (*QWEN, DINO)
V2_MAX_COUNT = 999


def donors_for(rows):
    ordered = sorted(rows, key=lambda row: sha256(f"17:shuffle:{row['image_id']}".encode()).digest())
    require(len(rows) > 1 and len({row["image_id"] for row in rows}) == len(rows),
            "shuffle requires distinct parent images")
    return {row["image_id"]: donor["class"] for row, donor in zip(ordered, ordered[1:] + ordered[:1])}


def parse_count(reply):
    """Accept a single unsigned decimal integer, with surrounding whitespace."""
    token = reply.strip()
    return int(token) if re.fullmatch(r"[0-9]+", token) else None


def read_predictions(directory, name, rows):
    field = "raw_text" if name in QWEN else "count"
    index = {}
    for line in (directory / f"{name}.jsonl").read_text().splitlines():
        record = json.loads(line)
        require(isinstance(record, dict) and record.keys() == {"image_id", field}
                and isinstance(record["image_id"], str), f"invalid prediction record: {name}")
        key, value = record["image_id"], record[field]
        require(key not in index, f"duplicate prediction: {name}")
        if name in QWEN:
            require(isinstance(value, str), f"expected a raw Qwen reply: {name}")
            index[key] = parse_count(value)
        else:
            require(type(value) is int and value >= 0, "invalid DINO count")
            index[key] = value
    require(index.keys() == {row["image_id"] for row in rows}, f"prediction coverage mismatch: {name}")
    return [index[row["image_id"]] for row in rows]


def outcomes(gold, predictions, *, maximum=None):
    exact, errors, within, malformed, presence = [], [], [], [], []
    for true, pred in zip(gold, predictions, strict=True):
        valid = pred is not None and (maximum is None or pred <= maximum)
        error = abs(pred - true) if valid else max(true, 10)
        exact.append(valid and error == 0)
        errors.append(error)
        within.append(valid and error <= 1)
        malformed.append(not valid)
        presence.append(valid and (pred > 0) == (true > 0))
    return {
        "exact": np.asarray(exact, dtype=np.int8),
        "mae": np.asarray(errors, dtype=np.float64),
        "within_1": np.asarray(within),
        "malformed_rate": np.asarray(malformed),
        "presence_accuracy": np.asarray(presence),
    }


def score(rows, predictions, *, gate="v1"):
    require(gate in ("v1", "v2"), "unknown counting gate")
    maximum = V2_MAX_COUNT if gate == "v2" else None
    gold = [row["count"] for row in rows]
    present = np.asarray(gold) > 0
    groups = {"overall": np.ones_like(present), "present": present, "absent": ~present}
    metrics, values = {}, {}
    for name in (*FILES, ZERO):
        values[name] = outcomes(
            gold, [0] * len(rows) if name == ZERO else predictions[name], maximum=maximum,
        )
        metrics[name] = {}
        for label, mask in groups.items():
            n = int(mask.sum())
            positive = mask & present
            metrics[name][label] = {
                "n": n,
                **{key: float(value[mask].mean()) if n else None for key, value in values[name].items()},
                "count_given_present_exact": (
                    float(values[name]["exact"][positive].mean()) if positive.any() else None
                ),
            }

    # The same image indices enter each comparison, in frozen manifest row order.
    draws = draws_for([len(rows)])
    comparisons = {}
    for metric, baseline in (
        ("exact", ZERO), ("mae", ZERO), ("exact", DINO),
        ("exact", "adapter-shuffled"), ("exact", "adapter-grey"),
    ):
        delta = values["adapter-real"][metric] - values[baseline][metric]
        comparisons[f"{metric}_vs_{baseline}"] = paired([delta], draws)
    mae = comparisons["mae_vs_always-0"]
    checks = {
        "exact_vs_always-0": positive_ci(comparisons["exact_vs_always-0"]),
        "mae_vs_always-0": mae["delta"] < 0 and mae["ci95"][1] < 0,
        "exact_vs_dino-035": positive_ci(comparisons["exact_vs_dino-035"]),
        "exact_vs_both_controls": all(comparisons[f"exact_vs_{name}"]["delta"] > 0
                                     for name in ("adapter-shuffled", "adapter-grey")),
    }
    donors = donors_for(rows)
    return {"verdict": "PASS" if all(checks.values()) else "FAIL",
            "checks": checks, "comparisons": comparisons, "metrics": metrics,
            "shuffle_same_class_donors": sum(row["class"] == donors[row["image_id"]] for row in rows)}


def score_files(directory, rows, *, gate="v1"):
    return score(rows, {name: read_predictions(directory, name, rows) for name in FILES}, gate=gate)


def verify_checksums(directory):
    expected = {f"{name}.jsonl" for name in FILES} | {"scores.json"}
    seen = set()
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        require(name in expected - seen and digest(directory / name) == checksum,
                "prediction output checksum mismatch")
        seen.add(name)
    require(seen == expected, "incomplete output checksums")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gate", choices=("v1", "v2"), default="v1")
    args = parser.parse_args()
    verify_checksums(args.predictions)
    if args.gate == "v2":
        recorded = json.loads((args.predictions / "scores.json").read_bytes())["provenance"]
        require(recorded["manifest_sha256"] == V2_MANIFEST_SHA, "prediction provenance does not match V2")
        rows = load_eval_rows(args.rows)
    else:
        rows = load_rows(args.rows)["eval"]
    print(json.dumps(score_files(args.predictions, rows, gate=args.gate), indent=2))


if __name__ == "__main__":
    main()
