"""Synthetic checks for V2 sampling, integrity and the single scoring change."""
from contextlib import nullcontext
import json
import tarfile
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from kaggle import build_counting_pack as pack
from kaggle import run_counting_eval as runner
from tools import counting_v2_manifest as v2
from tools.counting_v1_manifest import jsonl_bytes, prompt_for
from tools.test_counting_v1_manifest import xml
from tools.score_counting_v1 import FILES, score


@pytest.fixture
def records():
    rows = {}
    for category in v2.CLASSES:
        for index in range(200):
            image_id = f"fixture-{category}-{index}"
            rows[image_id] = {
                "filename": f"{image_id}.jpg", "counts": {category: 1} if index < 100 else {},
                "xml_sha256": "a" * 64,
            }
    return rows


@pytest.fixture
def freeze_inputs(tmp_path, monkeypatch, records):
    older = tmp_path / "earlier.json"
    older.write_text(json.dumps({"pairs": [{"image_id": "fixture-airplane-0"}]}))
    source_info = {"kind": "annotation_pack", "files_sha256": "b" * 64}
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps({
        "exclusion_manifest_sha256": v2.digest(older), "exclusion_images": 1, "source": source_info,
    }))
    monkeypatch.setattr(v2, "MANIFEST", prior)
    monkeypatch.setattr(v2, "TEST_IMAGES", len(records))
    monkeypatch.setattr(v2, "open_source", lambda _: nullcontext((None, source_info)))
    monkeypatch.setattr(v2, "load_split", lambda _, split: (records, {}))
    monkeypatch.setattr(v2, "load_rows", lambda _: {
        split: [{"image_id": f"fixture-airplane-{index}"}]
        for index, split in enumerate(("train", "select", "eval"), 1)
    })
    return tmp_path / "source", tmp_path / "v1", older, tmp_path / v2.ROWS_NAME, tmp_path / "v2.json"


def test_freeze_round_trip_and_exclusions(records, freeze_inputs):
    *_, rows_path, manifest = freeze_inputs
    v2.freeze(*freeze_inputs)
    pin = v2.digest(manifest)
    rows = v2.load_eval_rows(rows_path, manifest, pin)
    excluded = {f"fixture-airplane-{index}" for index in range(4)}
    assert len(rows) == 1000
    assert not {row["image_id"] for row in rows} & excluded
    assert rows_path.read_bytes() == jsonl_bytes(v2.select_eval(records, excluded))
    assert "fixture-" not in manifest.read_text()
    with pytest.raises(ValueError, match="outputs already exist"):
        v2.freeze(*freeze_inputs)
    rows_path.write_bytes(rows_path.read_bytes().replace(b"airplane", b"badplane", 1))
    with pytest.raises(ValueError, match="rows hash or size mismatch"):
        v2.load_eval_rows(rows_path, manifest, pin)
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="manifest hash mismatch"):
        v2.load_eval_rows(rows_path, manifest, pin)


def test_freeze_short_class_writes_nothing(records, freeze_inputs):
    *_, rows_path, manifest = freeze_inputs
    for record in records.values():
        record["counts"].pop("windmill", None)
    with pytest.raises(ValueError, match="windmill/present"):
        v2.freeze(*freeze_inputs)
    assert not rows_path.exists() and not manifest.exists()


def test_bound_applies_uniformly_and_v1_stays_unbounded():
    rows = [
        {"image_id": "fixture-a", "class": "ship", "count": 1000},
        {"image_id": "fixture-b", "class": "airplane", "count": 999},
        {"image_id": "fixture-c", "class": "ship", "count": 0},
    ]
    predictions = {name: [1000, 999, 1000] for name in FILES}
    original = score(rows, predictions)
    bounded = score(rows, predictions, gate="v2")
    for name in FILES:
        assert original["metrics"][name]["overall"]["malformed_rate"] == 0
        assert bounded["metrics"][name]["overall"] == {
            "n": 3, "exact": 1 / 3, "mae": 1010 / 3, "within_1": 1 / 3,
            "malformed_rate": 2 / 3, "presence_accuracy": 1 / 3, "count_given_present_exact": .5,
        }
    assert bounded["metrics"]["always-0"] == original["metrics"]["always-0"]


def test_v2_runner_builds_pack_from_checked_source(tmp_path, monkeypatch):
    mirror = tmp_path / "fixture.zip"
    annotation = xml("fixture-image", [])
    with ZipFile(mirror, "w") as archive:
        archive.writestr(f"{pack.ROOT}/Annotations/fixture-image.xml", annotation)
        archive.writestr(f"{pack.ROOT}/JPEGImages/fixture-image.jpg", b"synthetic JPEG")
    row = {"image_id": "fixture-image", "image": "fixture-image.jpg", "split": "eval",
           "class": "ship", "count": 0, "prompt": prompt_for("ship"),
           "xml_sha256": pack.sha256(annotation).hexdigest()}
    rows_path = tmp_path / v2.ROWS_NAME
    args = SimpleNamespace(gate="v2", rows=rows_path, source_zip=mirror)

    def load_rows(path):
        assert path == rows_path
        return [row]

    monkeypatch.setattr(runner, "load_eval_rows", load_rows)
    monkeypatch.setattr(pack, "ZIP_BYTES", mirror.stat().st_size)
    monkeypatch.setattr(pack, "ZIP_SHA256", pack.digest(mirror))
    splits, directory, pack_sha, manifest_sha = runner.prepare_pack(args, tmp_path)
    assert manifest_sha == v2.V2_MANIFEST_SHA
    with tarfile.open(directory / pack.PACK_NAME, "r:") as archive:
        pack.verify_pack(archive, directory, splits, pack_sha, manifest_sha)
        assert archive.getnames() == ["images/fixture-image.jpg", "PACK.json"]
