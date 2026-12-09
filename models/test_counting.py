"""Counting V2 parsing, serving contract and sealed artifact verification."""
from contextlib import nullcontext
import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from core.counting import COUNT_MALFORMED, category_for, count_prompt, parse_count
from models import counting


@pytest.mark.parametrize("reply, expected", [
    ("0", 0), (" \n00999 ", 999), ("1000", None), ("-1", None), ("+1", None),
    ("2 ships", None), ("", None), ("\n", None), ("`5`", None), ("2 3", None),
    ("1.0", None), ("１２", None),
])
def test_registered_parser(reply, expected):
    assert parse_count(reply) == expected


@pytest.mark.parametrize("question, category", [
    ("How many ships are in this image?", "ship"),
    ("Please count the planes.", "airplane"),
    ("Number of tanks in this scene?", "storage tank"),
    ("How many vehicles are in this image? Answer with one integer.", "vehicle"),
    ("How many moving ships are in this image?", None),
    ("Count ships and planes.", None),
    ("How many tanks and ships?", None),
    ("How many trees are there?", None),
    ("How many cars are there?", None),
])
def test_supported_category_normalization(question, category):
    assert category_for(question) == category


def test_bad_adapter_hash_is_rejected_before_loading(tmp_path, monkeypatch):
    files = {"adapter_model.safetensors": b"fixture weights", "adapter_config.json": b"{}"}
    pins = {}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
        pins[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    receipt = tmp_path / "ARTIFACT.json"
    receipt.write_text(json.dumps({"files": pins}))
    monkeypatch.setattr(counting, "RECEIPT_SHA", counting.sha256_file(receipt))
    monkeypatch.setattr(counting, "ADAPTER_SHA", pins["adapter_model.safetensors"]["sha256"])
    counting.verify_adapter(tmp_path)

    monkeypatch.setattr(counting.sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))
    monkeypatch.setattr(counting, "find_spec", lambda _: True)
    monkeypatch.setenv("SATQUERY_COUNTING_ADAPTER_DIR", str(tmp_path))
    base = Mock(side_effect=AssertionError("unverified adapter must stop before checking the base"))
    monkeypatch.setattr(counting, "validate_artifact", base)

    (tmp_path / "adapter_model.safetensors").write_bytes(b"invalid weights")
    provider = counting.CountingModel()
    assert provider.readiness().reason_code == "ARTIFACT_INVALID"
    with pytest.raises(RuntimeError, match="checksum"):
        provider._load()
    base.assert_not_called()
    assert provider._loaded is None
    (tmp_path / "adapter_model.safetensors").write_bytes(files["adapter_model.safetensors"])
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="receipt checksum"):
        counting.verify_adapter(tmp_path)


@pytest.mark.parametrize("reply, count", [("0", 0), ("2", 2), ("1000", None), ("2 ships", None)])
def test_inference_uses_pinned_prompt_and_decode_settings(tmp_path, monkeypatch, reply, count):
    model, processor = Mock(), Mock()
    monkeypatch.setattr(counting.sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    provider = counting.CountingModel()
    monkeypatch.setattr(provider, "_load", lambda: (model, processor))
    path = tmp_path / "synthetic.png"
    Image.new("RGB", (4, 4)).save(path)
    processor.return_value.to.return_value = inputs = InputTokens(input_ids=SimpleNamespace(shape=(1, 2)))
    model.generate.return_value = np.array([[0, 1, 2]])
    processor.batch_decode.return_value = [reply]
    result = provider.infer([str(path)], "How many ships are there?")
    assert processor.apply_chat_template.call_args.args[0][0]["content"][1]["text"] == count_prompt("ship")
    assert count_prompt("ship") == "How many ship are in this image? Answer with one integer."
    model.generate.assert_called_once_with(**inputs, max_new_tokens=8, do_sample=False, num_beams=1)
    assert processor.batch_decode.call_args.args[0].tolist() == [[2]]
    if count is None:
        assert "count" not in result and result["answer"] == COUNT_MALFORMED
    else:
        assert result["count"] == count


class InputTokens(dict):
    @property
    def input_ids(self):
        return self["input_ids"]


def mac_provider(monkeypatch, tmp_path, predict):
    from models.base import ModelReadiness
    from models.mac_adapters import SHARED_MPS
    monkeypatch.setattr(counting.sys, "platform", "darwin")
    monkeypatch.setattr(counting.CountingModel, "readiness", lambda _: ModelReadiness(True))
    monkeypatch.setattr(SHARED_MPS, "predict", predict)
    path = tmp_path / "ship.png"
    Image.new("RGB", (800, 800)).save(path)
    return counting.CountingModel(), str(path)


def test_flag_off_is_the_unchanged_path(monkeypatch, tmp_path):
    monkeypatch.delenv("SATQUERY_COUNT_ABSTAIN", raising=False)
    predict = Mock(return_value="3")
    provider, path = mac_provider(monkeypatch, tmp_path, predict)
    result = provider.infer([path], "How many ships are there?", declared_aerial=True)
    assert predict.call_args.kwargs == {"clean_up": False}  # no score extraction
    assert result["answer"] == "3 (ship)" and result["count"] == 3
    assert "abstention" not in json.dumps(result)


def test_flag_on_answers_above_and_abstains_below(monkeypatch, tmp_path):
    monkeypatch.setenv("SATQUERY_COUNT_ABSTAIN", "1")
    for score, abstain in ((0.999, False), (0.2, True)):
        lps = [float(np.log(score)), -0.1]
        predict = Mock(return_value=("3", ["3", "<|im_end|>"], lps))
        provider, path = mac_provider(monkeypatch, tmp_path, predict)
        result = provider.infer([path], "How many ships are there?", declared_aerial=True)
        assert predict.call_args.kwargs["with_scores"] is True
        trace = result["evidence"][0]["abstention"]
        assert trace["gate_commit"] == "65e6644" and trace["raw_score_uncalibrated"] == pytest.approx(score)
        if abstain:
            assert result["answer"] == "Low confidence: count not given." and "count" not in result
        else:
            assert result["answer"] == "3 (ship)" and result["count"] == 3
        assert "confidence" not in {k for k in result if k != "answer"}


def test_flag_on_malformed_abstains(monkeypatch, tmp_path):
    monkeypatch.setenv("SATQUERY_COUNT_ABSTAIN", "1")
    predict = Mock(return_value=("many", ["many"], [-0.1]))
    provider, path = mac_provider(monkeypatch, tmp_path, predict)
    result = provider.infer([path], "How many ships are there?", declared_aerial=True)
    assert result["answer"] == "Low confidence: count not given."
    assert result["evidence"][0]["abstention"]["reason"] == "malformed"


def test_flag_on_outside_validated_domain_is_unchanged(monkeypatch, tmp_path):
    monkeypatch.setenv("SATQUERY_COUNT_ABSTAIN", "1")
    predict = Mock(return_value="3")
    provider, path = mac_provider(monkeypatch, tmp_path, predict)
    result = provider.infer([path], "How many ships are there?", declared_aerial=False)  # not declared aerial
    assert predict.call_args.kwargs == {"clean_up": False} and result["count"] == 3
