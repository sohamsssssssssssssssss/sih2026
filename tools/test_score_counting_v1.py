"""Synthetic counting v1 cases, independent of private artifacts."""
import json

import numpy as np
from PIL import Image
import pytest

from kaggle.build_counting_pack import digest
from kaggle.run_counting_eval import count_kept_boxes, qwen_input
from tools.counting_v1_manifest import prompt_for
from tools.score_counting_v1 import (
    DINO, FILES, QWEN, donors_for, parse_count, read_predictions, score, score_files,
    verify_checksums,
)


def sample(n=20):
    return [{"image_id": f"fixture-{i}", "class": ("ship", "airplane")[i % 2],
             "count": 3 if i % 2 else 0} for i in range(n)]


def test_registered_parser():
    for reply, count in (("0", 0), (" 02\n", 2), ("12345678901234567890", 12345678901234567890)):
        assert parse_count(reply) == count
    for reply in ("", "-1", "+1", "1.0", "One", "1 2", "1\n2", "1,000", "2 ships", "[2]", "`2`", "２"):
        assert parse_count(reply) is None


def test_paired_gate_uses_control_points_and_shared_draws():
    rows = sample(100)
    gold = [row["count"] for row in rows]
    predictions = {name: [0] * len(rows) for name in FILES}
    predictions["adapter-real"] = gold
    predictions["adapter-shuffled"] = [1, *gold[1:]]
    predictions["base-qwen"] = gold
    result = score(rows, predictions)
    assert result["verdict"] == "PASS"
    assert result["comparisons"]["exact_vs_adapter-shuffled"] == {"delta": .01, "ci95": [0, .03]}
    assert result["comparisons"]["exact_vs_always-0"] == result["comparisons"]["exact_vs_dino-035"]
    rng = np.random.default_rng(17)
    indices = rng.integers(len(rows), size=(10000, len(rows)))
    expected = np.percentile(-np.asarray(gold)[indices].mean(axis=1), [2.5, 97.5], method="linear")
    assert result["comparisons"]["mae_vs_always-0"] == {"delta": -1.5, "ci95": expected.tolist()}
    assert result["metrics"]["always-0"]["overall"]["exact"] == .5

    predictions[DINO] = [1, *gold[1:]]
    result = score(rows, predictions)
    assert result["verdict"] == "FAIL"
    assert result["comparisons"]["exact_vs_dino-035"]["ci95"][0] == 0
    assert not result["checks"]["exact_vs_dino-035"]

    predictions[DINO] = [0] * len(rows)
    predictions["adapter-grey"] = gold
    assert not score(rows, predictions)["checks"]["exact_vs_both_controls"]


def test_exact_and_mae_zero_bounds_fail():
    rows = sample(100)
    predictions = {name: [0] * len(rows) for name in FILES}
    predictions["adapter-real"][1] = 3
    result = score(rows, predictions)
    assert result["comparisons"]["exact_vs_always-0"]["delta"] > 0
    assert result["comparisons"]["exact_vs_always-0"]["ci95"][0] == 0
    assert result["comparisons"]["mae_vs_always-0"]["delta"] < 0
    assert result["comparisons"]["mae_vs_always-0"]["ci95"][1] == 0
    assert result["verdict"] == "FAIL"


def test_malformed_stays_in_every_relevant_denominator():
    rows = sample(4)
    rows[1]["count"] = 15
    predictions = {name: [None, None, 1, 4] for name in FILES}
    result = score(rows, predictions)["metrics"]["adapter-real"]
    assert result["overall"] == {
        "n": 4, "exact": 0, "mae": 27 / 4, "within_1": .5, "malformed_rate": .5,
        "presence_accuracy": .25, "count_given_present_exact": 0,
    }
    assert result["present"]["mae"] == 8
    assert result["absent"]["mae"] == 5.5
    assert result["absent"]["count_given_present_exact"] is None


def test_control_input_rotation_and_grey_image():
    rows = sample(4)
    donors = donors_for(rows)
    # SHA-256 order of fixture-0 through fixture-3 under the gate's salt.
    assert list(donors) == ["fixture-3", "fixture-1", "fixture-2", "fixture-0"]
    assert donors == dict(zip(list(donors), ("airplane", "ship", "ship", "airplane"), strict=True))
    image = Image.new("RGB", (6, 4), (125, 52, 0))
    grey, prompt = qwen_input(image, rows[0], "adapter-grey", donors)
    assert grey.size == image.size and grey.getextrema() == ((128, 128),) * 3
    assert prompt == prompt_for("ship")
    assert qwen_input(image, rows[0], "adapter-shuffled", donors) == (image, prompt_for("airplane"))


def test_dino_uses_strict_score_and_nms_boundaries():
    boxes = [
        {"coordinates": [0, 0, 1, 1], "confidence": .9},
        {"coordinates": [0, 0, .75, 1], "confidence": .8},
        {"coordinates": [0, 0, .5, 1], "confidence": .7},
        {"coordinates": [.9, .9, 1, 1], "confidence": .35},
        {"coordinates": [1, 1, 1, 1], "confidence": .9},
    ]
    assert count_kept_boxes(reversed(boxes)) == 2
    assert count_kept_boxes([]) == 0


def test_private_prediction_files_require_full_coverage_and_checksums(tmp_path):
    rows = sample(2)
    for name in FILES:
        data = [{"image_id": row["image_id"],
                 **({"raw_text": str(row["count"])} if name in QWEN else {"count": 0})}
                for row in reversed(rows)]
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in data))
    report = score_files(tmp_path, rows)
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps(report))
    files = [*sorted(tmp_path.glob("*.jsonl")), scores]
    (tmp_path / "SHA256SUMS").write_text("".join(f"{digest(path)}  {path.name}\n" for path in files))
    verify_checksums(tmp_path)
    assert read_predictions(tmp_path, "adapter-real", rows) == [0, 3]
    path = tmp_path / "adapter-real.jsonl"
    prediction = json.dumps({"image_id": "fixture-0", "raw_text": "0"}) + "\n"
    path.write_text(prediction * 2)
    with pytest.raises(ValueError, match="duplicate prediction"):
        score_files(tmp_path, rows)
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_checksums(tmp_path)
    path.write_text(prediction)
    with pytest.raises(ValueError, match="coverage mismatch"):
        score_files(tmp_path, rows)
    (tmp_path / f"{DINO}.jsonl").write_text('{"image_id": "fixture-0", "count": true}\n')
    with pytest.raises(ValueError, match="invalid DINO count"):
        read_predictions(tmp_path, DINO, rows)
