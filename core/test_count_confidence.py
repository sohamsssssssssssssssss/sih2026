import json
from unittest.mock import Mock

import numpy as np
import pytest

from core import count_confidence as cc
from eval import confidence_count as runner


def sel(threshold):
    return {"platt": {"coef": 3.0, "intercept": 2.0}, "threshold": threshold}


def digits(score):
    return ["7", "<|im_end|>"], [float(np.log(score)), -0.3]


def test_flag_is_off_by_default_and_on_only_for_one(monkeypatch):
    monkeypatch.delenv("SATQUERY_COUNT_ABSTAIN", raising=False)
    assert cc.enabled() is False
    monkeypatch.setenv("SATQUERY_COUNT_ABSTAIN", "true")
    assert cc.enabled() is False
    monkeypatch.setenv("SATQUERY_COUNT_ABSTAIN", "1")
    assert cc.enabled() is True


def test_threshold_boundary_equal_answers_just_below_abstains():
    t = cc._confidence(0.7, 3.0, 2.0)
    texts, lps = digits(0.7)
    assert cc.decide(True, texts, lps, sel(t))["abstain"] is False  # conf == threshold is answered
    texts, lps = digits(0.7 - 1e-6)
    d = cc.decide(True, texts, lps, sel(t))
    assert d["abstain"] is True and d["reason"] == "below_threshold"


def test_malformed_reply_abstains_with_reason_and_zero_score():
    d = cc.decide(False, ["x"], [-0.1], sel(0.1))
    assert d["abstain"] and d["reason"] == "malformed" and d["trace"]["raw_score_uncalibrated"] == 0.0


def test_no_qualifying_threshold_means_never_answers():
    texts, lps = digits(0.999)
    assert cc.decide(True, texts, lps, sel(None))["abstain"] is True


def test_trace_has_gate_and_labels_and_no_calibrated_value():
    texts, lps = digits(0.9)
    out = cc.decide(True, texts, lps, sel(0.1))
    trace = out["trace"]
    assert trace["gate"] == "CONFIDENCE-COUNT-V1" and trace["gate_commit"] == "65e6644"
    assert "raw_score_uncalibrated" in trace and not any("confidence" in k for k in trace)
    assert "confidence" not in json.dumps(out).replace("low_confidence", "")


def test_matches_the_gate_runner_definitions():
    texts, lps = ["1", "2", "<|im_end|>"], [-0.1, -0.25, -0.4]
    assert cc.number_logprob(texts, lps) == runner.number_logprob(texts, lps)
    for lp, ok in ((-0.35, True), (-0.35, False), (None, True)):
        assert cc.raw_score(lp, ok) == runner.raw_score(lp, ok)
    scores = np.array([0.0, 1e-20, 0.05, 0.5, 0.99])
    a, b = 3.7811117650118082, 2.1194122876712367
    assert [cc._confidence(s, a, b) for s in scores] == runner.platt_apply(scores, a, b).tolist()


def test_selection_is_pinned_and_matches_the_committed_record():
    s = cc.load_selection()
    assert s["threshold"] == pytest.approx(0.8140058140214318) and s["code_commit"] == "62dc08e"


def test_changed_selection_fails_closed(tmp_path):
    p = tmp_path / "selection.json"
    p.write_text(cc.SELECTION.read_text().replace("0.8140", "0.1140"))
    with pytest.raises(ValueError, match="pinned hash"):
        cc.load_selection(p)
