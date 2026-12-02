"""Freeze or verify the private counting V2 eval rows."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from kaggle.build_counting_pack import MANIFEST, MANIFEST_SHA, digest, load_rows, require
from tools.counting_v1_manifest import (
    CLASSES, SEED, ZIP_BYTES, ZIP_SHA256, ZIP_URL, jsonl_bytes, load_split, open_source,
    pairs_for, prompt_for,
)

V2_MANIFEST = MANIFEST.with_name("MANIFEST-V2.json")
V2_MANIFEST_SHA = "8770896c20454ea704a66de4d285bcc4e7e9509cd415ac30dc554002041f79c2"
ROWS_NAME = "eval-v2.jsonl"
PER_CELL = 25
TEST_IMAGES = 11_734


def select_eval(records, excluded):
    rows, shortfalls = pairs_for(records, "eval", excluded, allow_short=True)
    require(not shortfalls, f"V2 class/label quota shortfall: {shortfalls}")
    return rows


def validate_eval(rows):
    ids = set()
    for row in rows:
        image_id, category, count = row["image_id"], row["class"], row["count"]
        require(isinstance(image_id, str) and re.fullmatch(r"[A-Za-z0-9_-]+", image_id)
                and image_id not in ids and row["image"] == image_id + ".jpg"
                and row["split"] == "eval" and category in CLASSES
                and type(count) is int and count >= 0 and row["prompt"] == prompt_for(category)
                and re.fullmatch(r"[0-9a-f]{64}", row["xml_sha256"]), "invalid frozen V2 row")
        ids.add(image_id)
    quotas = Counter((row["class"], row["count"] > 0) for row in rows)
    require(quotas == {(category, present): PER_CELL for category in CLASSES for present in (True, False)},
            "V2 class/label quota mismatch")
    return {
        "source_list": "test", "items": len(rows), "images": len(ids), "classes": len(CLASSES),
        "present": sum(row["count"] > 0 for row in rows),
        "absent": sum(row["count"] == 0 for row in rows),
    }


def freeze(source, prior_rows, older_sample, output, manifest):
    require(not output.exists() and not manifest.exists(), "V2 freeze outputs already exist")
    prior_manifest = json.loads(MANIFEST.read_bytes())
    prior_splits = load_rows(prior_rows)
    older_sha = digest(older_sample)
    require(older_sha == prior_manifest["exclusion_manifest_sha256"], "older count sample SHA-256 mismatch")
    older_ids = {row["image_id"] for row in json.loads(older_sample.read_bytes())["pairs"]}
    require(len(older_ids) == prior_manifest["exclusion_images"], "older count sample inventory mismatch")
    v1_ids = {row["image_id"] for items in prior_splits.values() for row in items}
    excluded = v1_ids | older_ids
    with open_source(source) as (archive, source_info):
        if source_info["kind"] == "annotation_pack":
            require(source_info == prior_manifest["source"], "annotation pack differs from V1 source")
        records, dropped = load_split(archive, "eval")
    require(len(records) + sum(dropped.values()) == TEST_IMAGES, "unexpected DIOR test inventory")
    rows = select_eval(records, excluded)
    info = validate_eval(rows)
    require(all(row["image_id"] not in excluded for row in rows), "V2 image overlaps a prior split")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(jsonl_bytes(rows))
    report = {
        "seed": SEED, "source": source_info,
        "zip": {"url": ZIP_URL, "sha256": ZIP_SHA256, "bytes": ZIP_BYTES},
        "exclusions": {"v1_manifest_sha256": MANIFEST_SHA, "v1_images": len(v1_ids),
                       "older_sample_sha256": older_sha, "older_sample_images": len(older_ids),
                       "unique_images": len(excluded), "overlap_with_valid_test": len(excluded & records.keys())},
        "splits": {"eval": {**info, "shortfalls": {}, "dropped_before_sampling": dropped,
                            "available_after_exclusions": len(records.keys() - excluded),
                            "file": ROWS_NAME, "bytes": output.stat().st_size, "sha256": digest(output)}},
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x") as stream:
        stream.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


def load_eval_rows(path, manifest=V2_MANIFEST, manifest_sha=V2_MANIFEST_SHA):
    require(digest(manifest) == manifest_sha, "frozen V2 manifest hash mismatch")
    info = json.loads(manifest.read_bytes())["splits"]["eval"]
    require(path.name == info["file"] and path.stat().st_size == info["bytes"]
            and digest(path) == info["sha256"], "frozen V2 rows hash or size mismatch")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    require(all(info[key] == value for key, value in validate_eval(rows).items()), "V2 row inventory mismatch")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "v1-rows", "older-sample", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    require(args.output.name == ROWS_NAME and not args.output.resolve().is_relative_to(MANIFEST.parents[2]),
            "use an eval-v2.jsonl path outside the repository")
    freeze(args.source, args.v1_rows, args.older_sample, args.output, V2_MANIFEST)


if __name__ == "__main__":
    main()
