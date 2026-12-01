"""Freeze counting v1 samples from the DIOR VOC mirror (IDs, labels and hashes; no images).

Reads the pinned zip in place, or the extracted annotation pack built by
kaggle/dior_voc_annotation_pack_cell.txt (XML + split lists + JPEG names only). Restricted rows are written only to a local directory
(--out-dir, outside the repo); the tracked manifest carries hashes and aggregate counts.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import random
import re
from xml.etree import ElementTree
from zipfile import ZipFile


SEED = 17
ZIP_SHA256 = "7a386a56ba815333627d89d3b8b372d1af2a07b78955c017530ec62b7f1e0540"
ZIP_BYTES = 7_423_852_627
ZIP_URL = "https://zenodo.org/records/11213149/files/DIOR-VOC.zip"
ROOT = "DIOR-VOC/VOC2007"
CLASSES = ["airplane", "airport", "baseballfield", "basketballcourt", "bridge", "chimney", "dam",
           "expressway_service_area", "expressway_toll_station", "golffield", "groundtrackfield",
           "harbor", "overpass", "ship", "stadium", "storagetank", "tenniscourt", "trainstation",
           "vehicle", "windmill"]
PROMPT_NAMES = {"baseballfield": "baseball field", "basketballcourt": "basketball court",
                "golffield": "golf field", "groundtrackfield": "ground track field",
                "storagetank": "storage tank", "tenniscourt": "tennis court", "trainstation": "train station"}
# split name in the registration -> VOC ImageSets/Main split file
SOURCE = {"train": "train", "select": "val", "eval": "test"}
QUOTA = {"train": 5000, "select": 500, "eval": 1000}
PRESENT_FRACTION = 0.5


class InvalidAnnotation(ValueError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def prompt_for(category):
    return f"How many {PROMPT_NAMES.get(category, category.replace('_', ' '))} are in this image? Answer with one integer."


def normalise(label):
    return re.sub(r"[^a-z0-9]", "", (label or "").lower())


def parse_voc(xml_bytes, image_id, known):
    """(filename, per-class counts) for one VOC XML. Raises InvalidAnnotation with a reason."""
    try:
        annotation = ElementTree.fromstring(xml_bytes)
    except ElementTree.ParseError as exc:
        raise InvalidAnnotation("parse_error") from exc
    name = annotation.findtext("filename")
    if not name or Path(name).name != name or Path(name).stem != image_id:
        raise InvalidAnnotation("bad_filename")
    try:
        size = (int(annotation.findtext("size/width")), int(annotation.findtext("size/height")))
    except (TypeError, ValueError):
        size = None
    if size != (800, 800):
        raise InvalidAnnotation("nonstandard_size")
    counts = Counter()
    for obj in annotation.findall("object"):
        category = known.get(normalise(obj.findtext("name")))
        if category is None:
            raise InvalidAnnotation("unknown_class")
        try:
            box = [float(obj.findtext(f"bndbox/{key}")) for key in ("xmin", "ymin", "xmax", "ymax")]
        except (TypeError, ValueError):
            box = [math.nan] * 4
        if not all(math.isfinite(v) and 0 <= v <= 800 for v in box) or box[2] <= box[0] or box[3] <= box[1]:
            raise InvalidAnnotation("bad_bbox")
        counts[category] += 1  # difficult and truncated objects are counted, as in the earlier DIOR work
    return name, counts


class AnnotationPack:
    """Extracted dior-voc-annotations pack (from kaggle/dior_voc_annotation_pack_cell.txt), read like the zip.
    Verifies INVENTORY.json against the pinned mirror and every file against FILES.sha256 before use."""

    def __init__(self, directory):
        self.directory = Path(directory)
        inventory = json.loads((self.directory / "INVENTORY.json").read_text())
        if inventory["zip"]["sha256"] != ZIP_SHA256 or inventory["zip"]["bytes"] != ZIP_BYTES:
            raise ValueError("pack INVENTORY.json does not name the pinned mirror")
        if inventory.get("images_included") is not False or inventory["root"] != ROOT:
            raise ValueError("pack INVENTORY.json layout mismatch")
        listing = (self.directory / "FILES.sha256").read_bytes()
        if sha256(listing).hexdigest() != inventory["files_sha256"]:
            raise ValueError("FILES.sha256 does not match INVENTORY.json")
        self.files = {}
        for line in listing.decode().splitlines():
            digest, name = line.split("  ", 1)
            path = self.directory / name
            if ".." in Path(name).parts or sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"pack file hash mismatch: {name}")
            self.files[name] = path
        self.inventory = inventory
        self.jpegs = (self.directory / "jpeg_members.txt").read_text().split()

    def read(self, name):
        if name not in self.files:
            raise KeyError(name)
        return self.files[name].read_bytes()

    def namelist(self):
        return [*self.files, *self.jpegs]


def load_split(archive, split):
    """Parse one VOC split from the zip. Returns (records, dropped-by-reason)."""
    known = {normalise(c): c for c in CLASSES}
    names = set(archive.namelist())
    ids = archive.read(f"{ROOT}/ImageSets/Main/{SOURCE[split]}.txt").decode().split()
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate ids in {SOURCE[split]} list")
    records, dropped = {}, Counter()
    for image_id in sorted(ids):
        try:
            xml = archive.read(f"{ROOT}/Annotations/{image_id}.xml")
        except KeyError:
            dropped["missing_xml"] += 1
            continue
        try:
            filename, counts = parse_voc(xml, image_id, known)
        except InvalidAnnotation as exc:
            dropped[exc.reason] += 1
            continue
        if f"{ROOT}/JPEGImages/{filename}" not in names:
            dropped["missing_image"] += 1
            continue
        records[image_id] = {"filename": filename, "counts": dict(counts), "xml_sha256": sha256(xml).hexdigest()}
    return records, dict(sorted(dropped.items()))


def pairs_for(records, split, excluded=frozenset(), allow_short=False):
    """One (image, class) pair per image, 1:1 present/absent, quota spread over the 20 classes.
    Returns (rows, shortfalls) where shortfalls maps 'class/present|absent' to the missing count."""
    total = QUOTA[split]
    positives = int(total * PRESENT_FRACTION)
    negatives = total - positives
    rows, used, shortfalls = [], set(), {}
    for index, category in enumerate(CLASSES):
        for present, wanted in ((True, positives // len(CLASSES) + int(index < positives % len(CLASSES))),
                                (False, negatives // len(CLASSES) + int(index < negatives % len(CLASSES)))):
            pool = sorted(i for i, r in records.items()
                          if i not in excluded and i not in used and (r["counts"].get(category, 0) > 0) == present)
            random.Random(f"{SEED}:{split}:{category}:{present}").shuffle(pool)
            chosen = pool[:wanted]
            if len(chosen) < wanted:
                shortfalls[f"{category}/{'present' if present else 'absent'}"] = wanted - len(chosen)
            for image_id in chosen:
                used.add(image_id)
                record = records[image_id]
                rows.append({"split": split, "image_id": image_id, "image": record["filename"],
                             "class": category, "count": record["counts"].get(category, 0),
                             "prompt": prompt_for(category), "xml_sha256": record["xml_sha256"]})
    if len(rows) < total and not allow_short:
        raise ValueError(f"{split}: only {len(rows)} of {total} pairs available")
    rows.sort(key=lambda r: (r["image_id"], r["class"]))
    return rows, shortfalls


def jsonl_bytes(rows):
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()


@contextmanager
def open_source(path):
    """The pinned zip (hash-checked) or an extracted annotation pack directory (INVENTORY-checked)."""
    if path.is_dir():
        pack = AnnotationPack(path)
        yield pack, {"kind": "annotation_pack", "files_sha256": pack.inventory["files_sha256"]}
        return
    digest = file_digest(path.open("rb"), "sha256").hexdigest()
    if digest != ZIP_SHA256 or path.stat().st_size != ZIP_BYTES:
        raise ValueError(f"zip sha256 {digest} / {path.stat().st_size} bytes does not match the pinned mirror")
    with ZipFile(path) as archive:
        yield archive, {"kind": "zip"}


def freeze(source_path, exclusion_path, out_dir, manifest_path):
    excluded_manifest = json.loads(exclusion_path.read_text())
    excluded = {p["image_id"] for p in excluded_manifest["pairs"]}
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"zip": {"url": ZIP_URL, "sha256": ZIP_SHA256, "bytes": ZIP_BYTES},
              "seed": SEED, "exclusion_manifest_sha256": file_digest(exclusion_path.open("rb"), "sha256").hexdigest(),
              "exclusion_images": len(excluded), "splits": {}}
    with open_source(source_path) as (archive, source_info):
        report["source"] = source_info
        for split in ("train", "select", "eval"):
            source = "val" if split == "select" else ("test" if split == "eval" else "train")
            records, dropped = load_split(archive, split)
            rows, shortfalls = pairs_for(records, split, excluded if split == "select" else frozenset(), allow_short=split == "train")
            data = jsonl_bytes(rows)
            (out_dir / f"{split}.jsonl").write_bytes(data)
            present = sum(r["count"] > 0 for r in rows)
            report["splits"][split] = {
                "source_list": source, "items": len(rows), "images": len({r["image_id"] for r in rows}),
                "present": present, "absent": len(rows) - present, "classes": len({r["class"] for r in rows}),
                "dropped_before_sampling": dropped, "available_images": len(records),
                "shortfalls": shortfalls, "sha256": sha256(data).hexdigest()}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def verify(out_dir, manifest_path):
    """Recompute each frozen split hash from the local rows and compare with the tracked manifest."""
    manifest = json.loads(manifest_path.read_text())
    problems = []
    for split, info in manifest["splits"].items():
        rows = [json.loads(line) for line in (out_dir / f"{split}.jsonl").read_text().splitlines()]
        if sha256(jsonl_bytes(rows)).hexdigest() != info["sha256"]:
            problems.append(split)
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "verify"])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--zip", type=Path, help="the pinned DIOR-VOC.zip")
    source.add_argument("--pack", type=Path, help="extracted dior-voc-annotations directory (has INVENTORY.json)")
    parser.add_argument("--exclusion", type=Path, help="prior val sample manifest; its images are excluded from select")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("results/counting/MANIFEST.json"))
    args = parser.parse_args()
    if args.command == "freeze":
        if args.exclusion is None or (args.zip or args.pack) is None:
            parser.error("freeze needs --exclusion and one of --zip or --pack")
        freeze(args.zip or args.pack, args.exclusion, args.out_dir, args.manifest)
    else:
        problems = verify(args.out_dir, args.manifest)
        if problems:
            raise SystemExit(f"hash mismatch: {problems}")


if __name__ == "__main__":
    main()
