import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from change import oscd_data as D, oscd_eval as E, oscd_runner as R, siamese as S


# ---- labels ----
def test_label_maps_1_to_0_and_2_to_1():
    assert D.label_from_tif(np.array([[1, 2], [2, 1]])).tolist() == [[0, 1], [1, 0]]


@pytest.mark.parametrize("bad", [0, 3, 255])
def test_label_rejects_other_values(bad):
    with pytest.raises(ValueError, match="STOP"):
        D.label_from_tif(np.array([1, 2, bad]))


OSCD = Path(os.environ.get("OSCD_ROOT", Path.home() / "oscd"))


@pytest.mark.skipif(not OSCD.exists(), reason="OSCD archive not present")
def test_loader_change_counts_match_the_amendment():
    tr, te = D.read_split(OSCD)
    for split, names, total in (("train", tr, 149190), ("test", te, 159077)):
        n = sum(int(D.load_label(D.city_files(OSCD, c, split)[1]).sum()) for c in names)
        assert n == total


def test_split_check_stops_on_wrong_counts(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images/train.txt").write_text("a,b")
    (tmp_path / "images/test.txt").write_text("c")
    with pytest.raises(ValueError, match="STOP"):
        D.read_split(tmp_path)


def test_validation_cities_are_seed_17_and_order_independent():
    names = [f"c{i}" for i in range(14)]
    v = D.validation_cities(names)
    assert len(v) == 3 and v == D.validation_cities(names[::-1])
    assert v == sorted(np.random.default_rng(17).choice(sorted(names), 3, replace=False).tolist())


# ---- baselines ----
def test_cva_and_differencing_on_tiny_arrays():
    t1 = np.zeros((4, 1, 2)); t2 = np.zeros((4, 1, 2)); t2[:, 0, 1] = [3, 4, 0, 0]
    assert E.cva(t1, t2).tolist() == [[0.0, 5.0]]
    assert E.diff_gray(t1, t2).tolist() == [[0.0, 7 / 4]]


def test_otsu_splits_a_bimodal_histogram():
    v = np.r_[np.full(500, 1.0), np.full(500, 9.0)]
    assert 1.0 <= E.otsu(v) < 9.0


def test_f1_iou_and_empty_cases():
    c = E.counts(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
    assert c.tolist() == [1, 1, 1] and E.f1(c) == 0.5 and E.iou(c) == pytest.approx(1 / 3)
    assert E.f1(np.array([0, 0, 0])) == 0.0 and E.iou(np.array([0, 0, 0])) == 0.0


def test_threshold_sweep_picks_the_max_f1_threshold():
    y = np.array([0, 0, 0, 1, 1, 1])
    thr, f = E.sweep_probability([np.array([0.1, 0.2, 0.55, 0.6, 0.7, 0.9])], [y])
    assert f == 1.0 and thr == pytest.approx(0.55)  # perfect for t in [0.55, 0.6); the lowest is kept
    thr, f = E.sweep_probability([np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])], [y])
    assert f == 1.0 and thr == pytest.approx(0.3)


def test_best_threshold_ties_keep_the_lowest():
    assert E.best_threshold([np.array([0.0, 1.0])], [np.array([0, 1])], [0.2, 0.5, 0.8])[0] == 0.2


def test_strongest_baseline_tie_goes_to_a_then_b_then_c():
    rng = np.random.default_rng(0)
    y = np.zeros((20, 20), np.uint8); y[5:10, 5:10] = 1
    t1 = rng.normal(size=(4, 20, 20)).astype(np.float32); t2 = t1.copy(); t2[:, 5:10, 5:10] += 5
    base = R.select_baselines({"v": (t1, t2, y)}, ["v"])
    assert set(base["val_f1"]) == {"a", "b", "c"} and base["strongest"] in "abc"
    assert base["val_f1"][base["strongest"]] == max(base["val_f1"].values())


# ---- bootstrap ----
def test_bootstrap_is_deterministic_and_resamples_cities():
    m = np.array([[8, 2, 2], [5, 5, 5], [9, 1, 1], [1, 1, 8]]); b = np.array([[4, 6, 6], [3, 7, 7], [6, 4, 4], [1, 2, 8]])
    a1, a2 = E.bootstrap_diff(m, b), E.bootstrap_diff(m, b)
    assert a1 == a2 and a1[1] <= a1[2]
    idx = np.random.default_rng(17).integers(0, 4, size=(1000, 4))
    assert idx.shape == (1000, 4) and idx.max() == 3  # whole cities, with replacement


def test_degenerate_bootstrap_resample_gives_f1_zero():
    m = np.zeros((3, 3), np.int64)  # no tp, fp or fn anywhere
    assert E.bootstrap_diff(m, m) == (0.0, 0.0, 0.0)


# ---- gate ----
@pytest.mark.parametrize("kw,failed", [
    (dict(diff=0.05, ci_low=0.01, identity_fracs=[0.0, 0.01], swap_agreement=0.99, model_f1=0.4, prior_f1=0.0), []),
    (dict(diff=0.05, ci_low=0.0, identity_fracs=[0.0], swap_agreement=1.0, model_f1=0.4, prior_f1=0.0), ["a"]),
    (dict(diff=-0.01, ci_low=-0.05, identity_fracs=[0.0], swap_agreement=1.0, model_f1=0.4, prior_f1=0.0), ["a"]),
    (dict(diff=0.05, ci_low=0.01, identity_fracs=[0.0, 0.0101], swap_agreement=1.0, model_f1=0.4, prior_f1=0.0), ["b"]),
    (dict(diff=0.05, ci_low=0.01, identity_fracs=[0.0], swap_agreement=0.9899, model_f1=0.4, prior_f1=0.0), ["c"]),
    (dict(diff=0.05, ci_low=0.01, identity_fracs=[0.0], swap_agreement=1.0, model_f1=0.0, prior_f1=0.0), ["d"]),
])
def test_gate_conditions(kw, failed):
    g = E.evaluate_gate(**kw)
    assert g["failed"] == failed and g["outcome"] == ("FAIL" if failed else "PASS")


# ---- network ----
def test_swap_invariance_is_exact():
    torch.manual_seed(0)
    m = S.SiameseUNet().eval()
    a, b = torch.randn(2, 4, 32, 32), torch.randn(2, 4, 32, 32)
    with torch.no_grad():
        assert torch.equal(m(a, b), m(b, a))


def test_identical_pair_gives_zero_difference_features():
    m = S.SiameseUNet().eval()
    a = torch.randn(1, 4, 32, 32)
    with torch.no_grad():
        assert all(float(d.abs().max()) == 0.0 for d in m.encode_pair(a, a))


def test_predict_city_handles_sizes_not_divisible_by_16():
    m = S.SiameseUNet()
    t = np.random.default_rng(0).normal(size=(4, 37, 45)).astype(np.float32)
    assert S.predict_city(m, t, t, "cpu").shape == (37, 45)


def test_random_batch_identical_and_label_alignment():
    rng = np.random.default_rng(0)
    y = np.zeros((120, 120), np.uint8)
    a = np.random.default_rng(1).normal(size=(4, 120, 120)).astype(np.float32)
    t1, t2, yy = S.random_batch([(a, a + 1, y)], rng, batch=64, size=96, p_identical=1.0)
    assert torch.equal(t1, t2) and float(yy.sum()) == 0.0


# ---- end to end ----
def synthetic_pack(path, n_train=5, n_test=2):
    rng = np.random.default_rng(0)
    cities = {}
    names = [(f"tr{i}", "train") for i in range(n_train)] + [(f"te{i}", "test") for i in range(n_test)]
    val = D.validation_cities([n for n, s in names if s == "train"] if n_train >= 3 else [])
    Path(path).mkdir(parents=True)
    for n, s in names:
        t1 = rng.integers(100, 3000, size=(4, 112, 112)).astype(np.uint16); t2 = t1.copy()
        y = np.zeros((112, 112), np.uint8); y[30:60, 30:60] = 1; t2[:, 30:60, 30:60] += 2000
        np.savez_compressed(Path(path) / f"{n}.npz", t1=t1, t2=t2, label=y)
        cities[n] = {"split": "validation" if n in val else s, "sha256": D.sha256_file(Path(path) / f"{n}.npz"),
                     "total_px": y.size, "change_px": int(y.sum()), "shape": [112, 112]}
    (Path(path) / "MANIFEST.json").write_text(json.dumps({"val_cities": val, "norm": {"mean": [1500] * 4, "std": [800] * 4}, "cities": cities}))


def test_smoke_run_writes_valid_results_and_selection_first(tmp_path):
    pack = tmp_path / "pack"; synthetic_pack(pack)
    out, raw = tmp_path / "out", tmp_path / "raw"
    args = R.argparse.Namespace(pack=str(pack), out_dir=str(out), raw_dir=str(raw), code_commit="x", epochs=2, device="cpu",
                                progress=None, gate=None, small=True, save_maps=False, expect_manifest=None)
    r = R.run(args)
    assert (out / "selection.json").exists() and (out / "REPORT.md").exists()
    assert r["gate"]["outcome"] in ("PASS", "FAIL") and set(r["gate"]["conditions"]) == {"a", "b", "c", "d"}
    assert r["pooled"]["d"]["f1"] == 0.0 and 0.0 <= r["swap_agreement"] <= 1.0
    assert json.loads((out / "results.json").read_text())["selection"]["model"]["epoch"] in (1, 2)
    assert not list(raw.glob("*.npz"))  # no maps unless asked


def test_pack_hash_mismatch_stops(tmp_path):
    synthetic_pack(tmp_path / "p")
    with (tmp_path / "p/te0.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="STOP"):
        D.load_pack(tmp_path / "p")


def test_wrong_expected_manifest_stops(tmp_path):
    synthetic_pack(tmp_path / "p")
    args = R.argparse.Namespace(pack=str(tmp_path / "p"), out_dir=str(tmp_path / "o"), raw_dir=str(tmp_path / "r"), code_commit="x",
                                epochs=1, device="cpu", progress=None, gate=None, small=True, save_maps=False, expect_manifest="0" * 64)
    with pytest.raises(ValueError, match="STOP"):
        R.run(args)


def test_repro_rule_needs_pass_and_f1_within_tolerance():
    from change.repro_check import check
    run = lambda f1, outcome="PASS": {"pooled": {"model": {"f1": f1}}, "gate": {"outcome": outcome, "failed": []}}
    assert check(run(0.559), run(0.535))["reproduced"]
    assert not check(run(0.559), run(0.52))["reproduced"]
    assert not check(run(0.559), run(0.56, "FAIL"))["reproduced"]


def test_runner_saves_the_selected_checkpoint_before_test(tmp_path):
    src = (Path(R.__file__)).read_text()
    assert src.index('raw / "change-v2.pt"') < src.index("rows = {")
