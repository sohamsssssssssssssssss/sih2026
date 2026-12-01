import io
import json
from zipfile import ZipFile

import pytest

from tools.counting_v1_manifest import (
    CLASSES, QUOTA, ROOT, InvalidAnnotation, jsonl_bytes, load_split, pairs_for, parse_voc, prompt_for,
)

KNOWN = {c.replace("_", "").lower(): c for c in CLASSES}


def xml(image_id, objects, width=800, height=800, name=None):
    parts = "".join(
        f"<object><name>{label}</name><bndbox><xmin>{box[0]}</xmin><ymin>{box[1]}</ymin>"
        f"<xmax>{box[2]}</xmax><ymax>{box[3]}</ymax></bndbox></object>"
        for label, box in objects)
    return (f"<annotation><filename>{name or image_id + '.jpg'}</filename><size><width>{width}</width>"
            f"<height>{height}</height></size>{parts}</annotation>").encode()


def test_parse_counts_each_box_and_normalises_label_spelling():
    _, counts = parse_voc(xml("00001", [("vehicle", (1, 1, 5, 5)), ("vehicle", (9, 9, 20, 20)),
                                        ("expressway service area", (0, 0, 800, 800))]), "00001", KNOWN)
    assert counts == {"vehicle": 2, "expressway_service_area": 1}


@pytest.mark.parametrize("kwargs, reason", [
    ({"width": 802}, "nonstandard_size"),
    ({"objects": [("spaceship", (1, 1, 5, 5))]}, "unknown_class"),
    ({"objects": [("ship", (5, 5, 5, 9))]}, "bad_bbox"),
    ({"objects": [("ship", (1, 1, 900, 9))]}, "bad_bbox"),
    ({"name": "other.jpg"}, "bad_filename"),
])
def test_invalid_annotations_are_rejected_with_reason(kwargs, reason):
    kwargs.setdefault("objects", [])
    with pytest.raises(InvalidAnnotation) as caught:
        parse_voc(xml("00002", **kwargs), "00002", KNOWN)
    assert caught.value.reason == reason


def fake_records(n_per_class_pos, n_per_class_neg):
    """Synthetic image records: each class gets n positives and n negatives, one object per image."""
    records, k = {}, 0
    for category in CLASSES:
        for present, n in ((True, n_per_class_pos), (False, n_per_class_neg)):
            for _ in range(n):
                image_id = f"{k:05d}"
                k += 1
                records[image_id] = {"filename": f"{image_id}.jpg", "xml_sha256": "x",
                                     "counts": {category: 2} if present else {}}
    return records


def test_pairs_are_one_per_image_balanced_and_deterministic():
    records = fake_records(300, 300)  # train quota needs 125 per class and polarity, with room for cross-class draws
    rows, shortfalls = pairs_for(records, "train")
    assert len(rows) == QUOTA["train"] == len({r["image_id"] for r in rows})
    assert sum(r["count"] > 0 for r in rows) == QUOTA["train"] // 2
    assert shortfalls == {}
    assert {r["class"] for r in rows} == set(CLASSES)
    assert rows == pairs_for(records, "train")[0]


def test_excluded_images_never_enter_select():
    records = fake_records(100, 100)
    excluded = set(list(records)[::3])  # spread across classes, a third of every pool
    rows, _ = pairs_for(records, "select", frozenset(excluded))
    assert not {r["image_id"] for r in rows} & excluded


def _no_windmill_positives():
    # Removing every windmill positive leaves quota slots unfillable for that cell.
    records = fake_records(300, 300)
    for image_id in [i for i, r in records.items() if r["counts"].get("windmill")]:
        records[image_id]["counts"] = {}
    return records


def test_train_short_cell_is_recorded_not_padded():
    # Clarification: train may fall short; the shortfall is recorded per cell, nothing is refilled.
    rows, shortfalls = pairs_for(_no_windmill_positives(), "train", allow_short=True)
    assert len(rows) == 4875
    assert shortfalls == {"windmill/present": 125}
    assert not any(r["class"] == "windmill" and r["count"] > 0 for r in rows)


def test_select_short_cell_still_stops_the_freeze():
    with pytest.raises(ValueError, match=r"select: only \d+ of 500 pairs available"):
        pairs_for(_no_windmill_positives(), "select")


def test_eval_short_cell_still_stops_the_freeze():
    with pytest.raises(ValueError, match="eval: only"):
        pairs_for(_no_windmill_positives(), "eval")


def test_prompt_uses_registered_wording():
    assert prompt_for("ship") == "How many ship are in this image? Answer with one integer."
    assert prompt_for("baseballfield") == "How many baseball field are in this image? Answer with one integer."


def test_load_split_drops_nonstandard_size_and_missing_image(tmp_path):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(f"{ROOT}/ImageSets/Main/train.txt", "00001\n00002\n00003\n")
        archive.writestr(f"{ROOT}/Annotations/00001.xml", xml("00001", [("ship", (1, 1, 5, 5))]))
        archive.writestr(f"{ROOT}/JPEGImages/00001.jpg", b"img")
        archive.writestr(f"{ROOT}/Annotations/00002.xml", xml("00002", [("ship", (1, 1, 5, 5))], width=640))
        archive.writestr(f"{ROOT}/JPEGImages/00002.jpg", b"img")
        archive.writestr(f"{ROOT}/Annotations/00003.xml", xml("00003", [("ship", (1, 1, 5, 5))]))
    with ZipFile(buffer) as archive:
        records, dropped = load_split(archive, "train")
    assert list(records) == ["00001"]
    assert dropped == {"missing_image": 1, "nonstandard_size": 1}


def test_jsonl_bytes_are_stable_under_key_order():
    a = jsonl_bytes([{"b": 1, "a": 2}])
    assert a == jsonl_bytes([{"a": 2, "b": 1}])
    assert json.loads(a)["a"] == 2


def synthetic_pack(directory):
    """Build a pack shaped like kaggle/dior_voc_annotation_pack_cell.txt output."""
    from hashlib import sha256
    from tools.counting_v1_manifest import ZIP_BYTES, ZIP_SHA256
    members = {f"{ROOT}/ImageSets/Main/{s}.txt": b"00001\n00002\n" for s in ("train", "val", "test")}
    members[f"{ROOT}/Annotations/00001.xml"] = xml("00001", [("ship", (1, 1, 5, 5))])
    members[f"{ROOT}/Annotations/00002.xml"] = xml("00002", [], width=640)
    members["jpeg_members.txt"] = f"{ROOT}/JPEGImages/00001.jpg\n{ROOT}/JPEGImages/00002.jpg\n".encode()
    for name, data in members.items():
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_bytes(data)
    listing = "".join(f"{sha256(d).hexdigest()}  {n}\n" for n, d in sorted(members.items())).encode()
    (directory / "FILES.sha256").write_bytes(listing)
    (directory / "INVENTORY.json").write_text(json.dumps({
        "zip": {"sha256": ZIP_SHA256, "bytes": ZIP_BYTES}, "root": ROOT, "images_included": False,
        "files_sha256": sha256(listing).hexdigest()}))
    return directory


def test_annotation_pack_reads_like_the_zip(tmp_path):
    from tools.counting_v1_manifest import AnnotationPack
    pack = AnnotationPack(synthetic_pack(tmp_path))
    records, dropped = load_split(pack, "train")
    assert list(records) == ["00001"] and records["00001"]["counts"] == {"ship": 1}
    assert dropped == {"nonstandard_size": 1}


def test_annotation_pack_rejects_tampered_file(tmp_path):
    from tools.counting_v1_manifest import AnnotationPack
    synthetic_pack(tmp_path)
    (tmp_path / ROOT / "Annotations/00001.xml").write_bytes(xml("00001", [("ship", (1, 1, 5, 5))] * 2))
    with pytest.raises(ValueError, match="hash mismatch"):
        AnnotationPack(tmp_path)


def test_annotation_pack_rejects_other_mirror(tmp_path):
    from tools.counting_v1_manifest import AnnotationPack
    synthetic_pack(tmp_path)
    inventory = json.loads((tmp_path / "INVENTORY.json").read_text())
    inventory["zip"]["sha256"] = "0" * 64
    (tmp_path / "INVENTORY.json").write_text(json.dumps(inventory))
    with pytest.raises(ValueError, match="pinned mirror"):
        AnnotationPack(tmp_path)
