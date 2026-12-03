"""Offline adapter routing, integrity and shared-model invariants."""
from contextlib import contextmanager, nullcontext
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from core.adapter_domain import UNVERIFIED, VALIDATED, domain_label, refused_input, tested_expression as in_vocabulary
from core.grounding import parse_box
from eval.mac_adapter_parity import outcome, sample
from models import mac_adapters as mps


@pytest.mark.parametrize("raw, expected", [
    ("[0, 1, 1000, 999]", [0, .001, 1, .999]),
    ("[0, 0, 0, 1]", None), ("[1,2,3,4,5]", None), ("[0, 0, 1.0, 1000]", None),
    ("[false,0,1,2]", None), ("[-1,0,1,2]", None), ("[0,0,1,1001]", None),
    ("", None), ("```json\n[0,0,1,2]\n```", None),
])
def test_grounding_parser(raw, expected):
    assert parse_box(raw) == expected


def test_shared_base_is_loaded_once_and_switches_adapters_without_leaking_to_vqa(tmp_path, monkeypatch):
    runtime = mps.SharedQwenMPS()
    active = []
    model, processor = Mock(), Mock()
    monkeypatch.setenv(mps.BASE_ENV, str(tmp_path))
    monkeypatch.setattr(mps, "checked_adapter", lambda task: tmp_path / task)
    base = Mock(return_value=(model, processor))
    monkeypatch.setattr(runtime, "_load_base", base)
    load = Mock()
    monkeypatch.setattr(runtime, "_load_adapter", load)
    released = Mock()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext,
                                                             mps=SimpleNamespace(empty_cache=released)))
    generation = np.array([[2, 3]])
    model.set_adapter.side_effect = lambda task: setattr(model, "current", task)

    @contextmanager
    def disable():
        saved = model.current
        model.current = None
        try:
            yield
        finally:
            model.current = saved

    model.disable_adapter.side_effect = disable
    inputs = Mock()
    class Batch(dict):
        input_ids = generation[:, :1]

    inputs.to.return_value = Batch()
    processor.return_value = inputs
    processor.batch_decode.return_value = ["sample"]
    class Tensor:
        def __getitem__(self, key):
            return self

        def cpu(self):
            return generation

    model.generate.side_effect = lambda **_: (active.append(model.current), Tensor())[1]
    runtime.prepare(("grounding", "counting"))
    for task in ("grounding", "counting", None, "grounding"):
        assert runtime.predict(task, [object()], "test", 8) == "sample"
        assert runtime._model is model
    assert active == ["grounding", "counting", None, "grounding"]
    assert released.call_count == 4  # cached MPS blocks are returned after every request
    base.assert_called_once_with(tmp_path)
    assert [call.args[0] for call in load.call_args_list] == ["grounding", "counting"]


def test_untrusted_adapter_stops_before_base_load(tmp_path, monkeypatch):
    monkeypatch.setenv(mps.ADAPTERS["grounding"].env, str(tmp_path))
    (tmp_path / "ARTIFACT.json").write_text("{}")
    runtime = mps.SharedQwenMPS()
    load = Mock()
    monkeypatch.setattr(runtime, "_load_base", load)
    with pytest.raises(ValueError, match="receipt checksum"):
        runtime.prepare(("grounding",))
    load.assert_not_called()


@pytest.mark.parametrize("task, minimum", [("counting", 190), ("grounding", 180)])
def test_frozen_thresholds_and_fail_closed_release(task, minimum, tmp_path, monkeypatch):
    result = {"rows": 200, "agreement_hits": minimum, "mac_accuracy_hits": 100, "kaggle_accuracy_hits": 106,
              "receipt_sha256": mps.ADAPTERS[task].receipt, "adapter_sha256": mps.ADAPTERS[task].weight,
              "verdict": "PASS"}
    monkeypatch.setattr(mps, "fingerprint", lambda: {"device": "synthetic"})
    report = tmp_path / "REPORT.json"
    monkeypatch.setattr(mps, "REPORT", report)
    assert not mps.live_approved(task)

    def write():
        report.write_text(json.dumps({"preregistration": mps.PREREGISTRATION,
                                     "runtime": mps.fingerprint(), "tasks": {task: result}}))
    write()
    assert mps.live_approved(task)
    result["agreement_hits"] -= 1
    write()
    assert not mps.live_approved(task)
    result.update(agreement_hits=minimum, kaggle_accuracy_hits=107)
    write()
    assert not mps.live_approved(task)
    result.update(kaggle_accuracy_hits=106, adapter_sha256="0" * 64)
    write()
    assert not mps.live_approved(task)


def test_parity_pairs_keep_missing_and_malformed_rows():
    assert outcome("counting", "1000", "1000", 0) == (True, False, False)
    assert outcome("counting", " 0", "0", 0) == (False, True, True)
    assert outcome("grounding", "", "", [0, 0, 1, 1]) == (False, False, False)
    assert outcome("grounding", "[0,0,500,1000]", "[0,0,1000,1000]", [0, 0, 1, 1]) == (True, True, True)
    rows = [{"id": f"example-{index}", "count": index % 2} for index in range(204)]
    config = {"row_key": "id", "stratum": lambda row: row["count"], "strata": (1, 0)}
    chosen = list(sample(rows, **config))
    assert chosen == list(sample(reversed(rows), **config))
    assert sum(row["count"] for row in chosen) == 100 and len(chosen) == 200


def test_independent_counting_release_requires_report_and_matching_runtime(tmp_path, monkeypatch):
    scores = tmp_path / "scores.json"
    payload = mps.COUNTING_MAC_SCORES.read_bytes()
    scores.write_bytes(payload)
    result = json.loads(payload)
    monkeypatch.setattr(mps, "COUNTING_MAC_SCORES", scores)
    monkeypatch.setattr(mps, "fingerprint", lambda: result["qwen"]["runtime"])
    monkeypatch.setattr(mps, "live_approved", lambda task: False)
    monkeypatch.setenv(mps.MPS_ENV, "1")
    monkeypatch.setenv(mps.BASE_ENV, str(tmp_path))
    monkeypatch.setattr(mps, "checked_adapter", lambda task: tmp_path)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True))))

    assert mps.mps_readiness("counting").available
    assert not mps.mps_readiness("grounding").available
    scores.write_bytes(payload + b" ")
    assert not mps.mps_readiness("counting").available
    scores.write_bytes(payload)
    monkeypatch.setattr(mps, "fingerprint", lambda: {"runtime": "different"})
    assert not mps.mps_readiness("counting").available
    monkeypatch.setattr(mps, "fingerprint", Mock(side_effect=ImportError("dependency unavailable")))
    assert not mps.mps_readiness("counting").available


def test_rule_based_domain_and_optical_input():
    assert domain_label(rgb=True, declared_aerial=True, tested=True) == VALIDATED
    assert domain_label(rgb=True, declared_aerial=False, tested=True) == UNVERIFIED
    assert domain_label(rgb=False, declared_aerial=True, tested=True) == UNVERIFIED
    assert domain_label(rgb=True, declared_aerial=True, tested=False) == UNVERIFIED
    assert not in_vocabulary("unseen synthetic fixture datum")
    assert refused_input("S1", ("gray",))
    assert refused_input("S2", ("B02", "B03", "B04", "B08"))
    assert not refused_input("RGB_HR", ("red", "green", "blue"))


@pytest.mark.parametrize("size", [(800, 800), (512, 512), (1254, 1254), (1200, 800)])
def test_grounding_feeds_model_the_trained_800_frame(tmp_path, monkeypatch, size):
    from PIL import Image
    from models import grounding_adapter as ga

    seen = []
    monkeypatch.setattr(ga.SHARED_MPS, "predict", lambda task, images, *a: seen.append(images[0].size) or "[100, 200, 300, 400]")
    monkeypatch.setattr(ga.GroundingAdapter, "readiness", lambda self: SimpleNamespace(available=True))
    path = tmp_path / "x.png"
    Image.new("RGB", size).save(path)
    out = ga.GroundingAdapter().infer([path], "ship")
    assert seen == [(800, 800)]
    assert out["evidence"][1]["coordinates"] == [.1, .2, .3, .4]


@pytest.mark.parametrize("size", [(800, 800), (512, 512), (1024, 1024), (1200, 800), (800, 1200)])
def test_counting_feeds_model_the_validated_800_frame(tmp_path, monkeypatch, size):
    from PIL import Image
    from models import counting

    seen = []
    def predict(task, images, *args, **kwargs):
        seen.append(images[0])
        return "3"
    monkeypatch.setattr(counting.sys, "platform", "darwin")
    monkeypatch.setattr(counting.mac_adapters.SHARED_MPS, "predict", predict)
    monkeypatch.setattr(counting.CountingModel, "readiness", lambda self: SimpleNamespace(available=True))
    path = tmp_path / "x.png"
    Image.new("RGB", size, (10, 20, 30)).save(path)
    out = counting.CountingModel().infer([str(path)], "How many ships are in this image?")
    assert [image.size for image in seen] == [(800, 800)]
    assert out["count"] == 3
    if size == (800, 800):  # V2-Mac inputs reach the model byte-for-byte unchanged
        with Image.open(path) as original:
            assert seen[0].tobytes() == original.convert("RGB").tobytes()
