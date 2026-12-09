"""Counting abstention (docs/gates/CONFIDENCE-COUNT-V1.md). The calibrated probability failed its gate and is never shown.

Only the abstention rule is applied: the frozen Platt coefficients and threshold from the gate's selection record
turn the raw score into an internal number that is compared with the threshold and then discarded. Off unless
SATQUERY_COUNT_ABSTAIN=1. Same score definition as eval/confidence_count.py.
"""
import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np

SELECTION = Path(__file__).resolve().parents[1] / "results/confidence-count-v1/selection.json"
SELECTION_SHA256 = "4458382fbc2c31660e5a3f3f9bb78256fd3d6673d815802f68c3d06e6ae1fa67"
GATE = "CONFIDENCE-COUNT-V1"
GATE_COMMIT = "65e6644"
SELECTION_COMMIT = "df13c3c"
RESULT_COMMIT = "a84c7af"
CLIP = 1e-12
LOW_CONFIDENCE = "Low confidence: count not given."
SCORE_LABEL = "uncalibrated"


def enabled() -> bool:
    return os.environ.get("SATQUERY_COUNT_ABSTAIN") == "1"


def load_selection(path=SELECTION):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != SELECTION_SHA256:
        raise ValueError("Counting abstention selection record does not match its pinned hash.")
    return json.loads(payload)


def number_logprob(token_texts, token_logprobs):
    """Sum of log-probs of the generated tokens whose text contains a digit (end-of-sequence is excluded)."""
    picked = [lp for text, lp in zip(token_texts, token_logprobs) if re.search(r"[0-9]", text)]
    return float(sum(picked)) if picked else None


def raw_score(logprob, parseable):
    return float(np.exp(logprob)) if parseable and logprob is not None else 0.0


def _confidence(score, coef, intercept):
    """Internal only. Never returned to the caller as a number."""
    if score <= 0:
        return 0.0
    z = coef * float(np.log(max(score, CLIP))) + intercept
    return float(1 / (1 + np.exp(-z)))


def decide(parseable, token_texts, token_logprobs, selection=None):
    """Return the abstention decision and trace fields. The calibrated value is not part of the result."""
    selection = selection or load_selection()
    score = raw_score(number_logprob(token_texts, token_logprobs), parseable)
    threshold = selection["threshold"]
    if not parseable:
        reason = "malformed"
    elif threshold is None or _confidence(score, selection["platt"]["coef"], selection["platt"]["intercept"]) < threshold \
            or score <= 0:
        reason = "below_threshold"
    else:
        reason = None
    return {"abstain": reason is not None, "reason": reason,
            "trace": {"outcome": "abstained" if reason else "answered", "reason": reason,
                      "raw_score_uncalibrated": score, "gate": GATE, "gate_commit": GATE_COMMIT,
                      "selection_commit": SELECTION_COMMIT, "selection_sha256": SELECTION_SHA256}}
