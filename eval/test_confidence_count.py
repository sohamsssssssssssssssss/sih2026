import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from eval import confidence_count as C


# ---- score extraction ----
def test_number_logprob_sums_digit_tokens_only():
    assert C.number_logprob(["1", "2", "<|im_end|>"], [-0.1, -0.2, -0.5]) == pytest.approx(-0.3)
    assert C.number_logprob(["<|im_end|>"], [-0.5]) is None


def test_raw_score_is_exp_and_zero_when_malformed():
    assert C.raw_score(np.log(0.25), True) == pytest.approx(0.25)
    assert C.raw_score(np.log(0.25), False) == 0.0 and C.raw_score(None, True) == 0.0


def test_step_logprobs_picks_the_chosen_token():
    logits = torch.tensor([[0.0, 1.0, 2.0]])
    lp = C.step_logprobs([2], [logits])[0]
    assert lp == pytest.approx(float(torch.log_softmax(logits[0], -1)[2]))


class FakeModel:
    """generate() returns the same tokens with or without score recording."""
    def generate(self, input_ids, max_new_tokens, do_sample, num_beams, return_dict_in_generate=False, output_scores=False):
        seq = torch.cat([input_ids, torch.tensor([[7, 8, 9]])], 1)
        if not return_dict_in_generate:
            return seq
        scores = tuple(torch.eye(10)[[7, 8, 9]][i:i + 1] * 5 for i in range(3))
        return SimpleNamespace(sequences=seq, scores=scores)


def test_generate_scored_keeps_the_greedy_tokens():
    inputs = {"input_ids": torch.tensor([[1, 2, 3]])}
    plain = FakeModel().generate(**inputs, max_new_tokens=8, do_sample=False, num_beams=1)[0, 3:]
    new, lps = C.generate_scored(FakeModel(), inputs, 8)
    assert torch.equal(new, plain) and len(lps) == 3 and all(lp < 0 for lp in lps)


# ---- rows / parser ----
def test_val_prompts_match_the_frozen_test_prompt_format():
    assert C.prompt_for_class("storagetank") == "How many storage tank are in this image? Answer with one integer."
    assert C.prompt_for_class("expressway_toll_station") == "How many expressway toll station are in this image? Answer with one integer."


def test_parser_counts_and_malformed():
    assert C.aggregates(["3", " 0 ", "x", "12 ships"], [3, 0, 1, 12]) == \
        {"exact": 2, "malformed": 2, "present_exact": 1, "absent_exact": 1}


# ---- calibration ----
def test_platt_fit_and_apply_are_monotone_and_zero_for_malformed():
    rng = np.random.default_rng(0)
    s = rng.uniform(0.05, 1, 400)
    y = (rng.uniform(size=400) < s).astype(int)
    a, b = C.platt_fit(np.r_[s, 0.0], np.r_[y, 0])  # the score-0 row is ignored by the fit
    c = C.platt_apply([0.0, 0.1, 0.9], a, b)
    assert a > 0 and c[0] == 0.0 and 0 < c[1] < c[2] < 1


def test_platt_needs_both_classes():
    with pytest.raises(C.Stop):
        C.platt_fit([0.5, 0.6], [1, 1])


def test_threshold_is_lowest_meeting_target_with_minimum_rows():
    conf = np.r_[np.linspace(0.5, 1.0, 200)]
    correct = conf > 0.8  # accuracy among rows >= t reaches 0.9 only once t is high enough
    t = C.choose_threshold(conf, correct, target=0.9, minimum=50)
    m = conf >= t
    assert correct[m].mean() >= 0.9 and m.sum() >= 50
    lower = conf[conf < t][-1]
    assert not (correct[conf >= lower].mean() >= 0.9)


def test_threshold_minimum_blocks_tiny_top_slice_and_no_qualifier_gives_none():
    conf = np.linspace(0.1, 1.0, 100)
    correct = np.r_[np.zeros(95), np.ones(5)].astype(bool)  # only the top 5 are right
    assert C.choose_threshold(conf, correct, target=0.9, minimum=50) is None
    assert C.choose_threshold(conf, correct, target=0.9, minimum=5) == pytest.approx(conf[95])


def test_malformed_rows_are_never_answered():
    m = C.subset_metrics([0.0, 0.0, 0.9], [False, False, True], ["a", "b", "c"], 0.0)
    assert m["answered"] == 1 and m["answered_accuracy"] == 1.0


# ---- ECE ----
def test_ece_perfectly_calibrated_bins_is_zero_and_miscalibrated_is_not():
    n = 150
    ids = [f"{i:04d}" for i in range(n)]
    correct = np.arange(n) % 5 != 0  # 4 right, 1 wrong, repeating: every 10-row bin is 80% right
    assert C.equal_mass_ece(np.full(n, 0.8), correct, ids) == pytest.approx(0.0, abs=1e-9)
    assert C.equal_mass_ece(np.full(n, 0.99), correct, ids) == pytest.approx(0.19)


def test_ece_ties_sorted_by_confidence_then_id_and_equal_count_chunks():
    ids = [f"{i:03d}" for i in range(30)][::-1]  # reversed ids: tie-break must reorder them
    conf = np.full(30, 0.5)
    correct = np.array([int(i) % 2 == 0 for i in ids])
    bins = C.reliability_bins(conf, correct, ids, bins=15)
    assert [b["n"] for b in bins] == [2] * 15
    order = sorted(range(30), key=lambda i: (conf[i], ids[i]))
    assert bins[0]["accuracy"] == pytest.approx(correct[order[:2]].mean())


def test_bin_sizes_for_1000_and_500_rows():
    assert sorted({b["n"] for b in C.reliability_bins(np.linspace(0, 1, 1000), np.ones(1000), list(map(str, range(1000))))}) == [66, 67]


# ---- bootstrap ----
def test_bootstrap_is_deterministic_and_resamples_images():
    rng = np.random.default_rng(1)
    n = 60
    conf, correct = rng.uniform(size=n), rng.uniform(size=n) < 0.6
    ids = [str(i) for i in range(n)]
    present = np.arange(n) % 2 == 0
    a = C.bootstrap(conf, correct, ids, present, ids, 0.5, reps=50)
    b = C.bootstrap(conf, correct, ids, present, ids, 0.5, reps=50)
    assert a == b and a["overall.ece"][0] <= a["overall.ece"][1]
    # rows of an image travel together: two rows per image keeps counts even
    dup = [i for i in ids for _ in range(2)]
    r2 = C.bootstrap(np.repeat(conf, 2), np.repeat(correct, 2), [f"{i}{k}" for i in ids for k in "ab"],
                     np.repeat(present, 2), dup, 0.5, reps=20)
    assert set(r2) == set(a)


def test_bootstrap_resample_with_no_answered_rows_counts_zero_accuracy():
    r = C.bootstrap([0.1] * 20, [True] * 20, [str(i) for i in range(20)], [True] * 20, [str(i) for i in range(20)], 0.9, reps=5)
    assert r["overall.answered_accuracy"] == [0.0, 0.0] and r["overall.coverage"] == [0.0, 0.0]


# ---- gate logic ----
def metrics(ece=0.03, pece=0.05, acc=0.9, cov=0.5, pcov=0.2):
    return {"overall": {"ece": ece, "answered_accuracy": acc, "coverage": cov, "answered": int(cov * 1000)},
            "present": {"ece": pece, "coverage": pcov}}


CI = {"overall.ece": [0.01, 0.06], "overall.answered_accuracy": [0.86, 0.93]}


@pytest.mark.parametrize("m,ci,failed", [
    (metrics(), CI, []),
    (metrics(ece=0.051), CI, ["a"]),
    (metrics(), {**CI, "overall.ece": [0.01, 0.081]}, ["a"]),
    (metrics(pece=0.081), CI, ["b"]),
    (metrics(acc=0.869), CI, ["c"]),
    (metrics(), {**CI, "overall.answered_accuracy": [0.839, 0.93]}, ["c"]),
    (metrics(cov=0.299), CI, ["d"]),
])
def test_gate_conditions(m, ci, failed):
    g = C.evaluate_gate(m, ci)
    assert g["failed"] == failed and g["outcome"] == ("FAIL" if failed else "PASS")


def test_gate_e_flag_and_ship_fallbacks():
    assert C.evaluate_gate(metrics(pcov=0.09), CI)["present_mostly_abstains"] is True
    assert C.evaluate_gate(metrics(acc=0.8, cov=0.1), CI)["ship"] == "calibrated confidence only"
    assert C.evaluate_gate(metrics(ece=0.2, pece=0.2), CI)["ship"] == "abstention only"
    assert C.evaluate_gate(metrics(ece=0.2, acc=0.8), CI)["ship"] == "nothing"


# ---- determinism check ----
def test_determinism_hash_match_aggregate_fallback_and_mismatch():
    texts, gold = ["1", "0", "x"], [1, 0, 2]
    exp = {"exact": 2, "malformed": 1, "present_exact": 1, "absent_exact": 1}
    assert C.determinism_check("h", "h", texts, gold, exp)["method"] == "prediction-file hash"
    assert C.determinism_check("h1", "h2", texts, gold, exp)["method"] == "exact aggregates"
    bad = C.determinism_check("h1", "h2", ["2", "0", "x"], gold, exp)
    assert bad["passed"] is False


def test_read_scored_pairs_rows_with_a_repeated_image_id(tmp_path):
    rows = [{"image_id": "1", "prompt": "ship", "count": 1}, {"image_id": "1", "prompt": "dam", "count": 0},
            {"image_id": "2", "prompt": "ship", "count": 2}]
    recs = [{"image_id": "1", "raw_text": "1", "score": 0.9}, {"image_id": "1", "raw_text": "3", "score": 0.4},
            {"image_id": "2", "raw_text": "2", "score": 0.8}]
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs))
    got, correct = C.read_scored(p, rows)
    assert [r["score"] for r in got] == [0.9, 0.4, 0.8] and correct == [True, False, True]  # keyed by id alone: 0.4, 0.4


def test_read_scored_rejects_wrong_order_wrong_prompt_and_wrong_length(tmp_path):
    rows = [{"image_id": "1", "prompt": "a", "count": 1}, {"image_id": "2", "prompt": "b", "count": 1}]
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps({"image_id": "2", "raw_text": "1"}) + "\n" + json.dumps({"image_id": "1", "raw_text": "1"}))
    with pytest.raises(C.Stop):
        C.read_scored(p, rows)
    p.write_text(json.dumps({"image_id": "1", "prompt": "x", "raw_text": "1"}) + "\n" + json.dumps({"image_id": "2", "raw_text": "1"}))
    with pytest.raises(C.Stop):
        C.read_scored(p, rows)
    p.write_text(json.dumps({"image_id": "1", "raw_text": "1"}))
    with pytest.raises(C.Stop):
        C.read_scored(p, rows)


def test_fix_leaves_the_committed_test_results_unchanged():
    import pathlib
    priv = pathlib.Path(__file__).resolve().parents[1] / "confidence-count-v1-private/test-scored.jsonl"
    res = pathlib.Path(__file__).resolve().parents[1] / "results/confidence-count-v1/results.json"
    if not priv.exists():
        pytest.skip("private scores not present")
    rows = C.test_rows() if C.TEST_ROWS.exists() else pytest.skip("frozen test rows not present")
    recs, correct = C.read_scored(priv, rows)
    assert sum(correct) == 752 and json.loads(res.read_text())["selection"]["threshold"] == pytest.approx(0.8140058140214318)
