"""Synthetic CPU tests for the FUSION-V1 runner. No real data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
for _name in ("pandas", "pyarrow", "sklearn", "torchvision", "scipy"):
    pytest.importorskip(_name)

from ben import cloud_mask, fusion, landcover  # noqa: E402
from ben.test_landcover import make_pack  # noqa: E402


def test_mask_coverage_nesting_and_determinism():
    rank = cloud_mask.patch_ranks(["p1", "p2"])
    masks = {lv: cloud_mask.mask(rank, lv / 100) for lv in cloud_mask.LEVELS}
    for level, m in masks.items():
        assert np.all(np.abs(m.mean((1, 2)) - level / 100) <= 0.005)
    assert not masks[0].any()
    assert np.all(masks[50][masks[25]]) and np.all(masks[75][masks[50]])
    assert np.array_equal(cloud_mask.patch_ranks(["p2"])[0], rank[1])  # same id, any order -> same mask
    assert not np.array_equal(rank[0], rank[1])


def test_train_masks_stay_within_range():
    coverage = cloud_mask.train_masks(np.random.default_rng(0), 32).mean((1, 2))
    assert coverage.max() <= 0.755 and coverage.std() > 0.05


def test_cloud_is_written_before_normalisation():
    arrays = {"s2": np.full((2, 4, 120, 120), 1000, np.uint16)}
    stats = {"s2": {"scale": 1e-4, "mean": [0.1, 0.2, 0.3, 0.4], "std": [0.5, 0.25, 0.2, 0.1]}}
    cloudy = np.zeros((2, 120, 120), bool); cloudy[:, 0, 0] = True
    x = fusion.batch(arrays, stats, "s2", np.array([0, 1]), cloudy, torch.device("cpu")).numpy()
    for band, (mean, std) in enumerate(zip(stats["s2"]["mean"], stats["s2"]["std"])):
        assert x[0, band, 0, 0] == pytest.approx((0.6 - mean) / std, abs=1e-5)
        assert x[0, band, 0, 1] == pytest.approx((0.1 - mean) / std, abs=1e-5)
    assert (arrays["s2"] == 1000).all()  # source pixels untouched


def test_shuffle_has_no_fixed_points_and_is_deterministic():
    for n in (2, 20, 6000):
        source = fusion.shuffle_source(n)
        assert not (source == np.arange(n)).any() and sorted(source) == list(range(n))
        assert np.array_equal(source, fusion.shuffle_source(n))


def test_late_fusion_is_the_mean_of_logits():
    assert np.array_equal(fusion.late(np.array([[2.0, -4.0]]), np.array([[0.0, 2.0]])), [[1.0, -1.0]])


GOOD = (0.02, 0.01)
BAD = (0.001, -0.004)


@pytest.mark.parametrize("at50, at75, clear, control_low, failed, wording", [
    (GOOD, GOOD, (0.62, 0.625), -0.01, [], "all four conditions pass"),
    (BAD, GOOD, (0.62, 0.62), -0.01, ["a"], "only above 50%"),
    (GOOD, BAD, (0.62, 0.62), -0.01, ["b"], "failed condition(s) under simulated cloud: b"),
    (BAD, BAD, (0.62, 0.62), -0.01, ["a", "b"], "no gain from SAR"),
    (GOOD, GOOD, (0.60, 0.62), -0.01, ["c"], "failed condition(s) under simulated cloud: c"),
    (GOOD, GOOD, (0.62, 0.62), 0.003, ["d"], "no gain from SAR"),
    ((-0.02, -0.03), GOOD, (0.62, 0.62), 0.0, ["a"], "only above 50%"),
])
def test_gate_rules(at50, at75, clear, control_low, failed, wording):
    verdict = fusion.evaluate_gate({50: at50, 75: at75}, clear, control_low)
    assert [k for k, ok in verdict["conditions"].items() if not ok] == failed
    assert verdict["outcome"] == ("FAIL" if failed else "PASS")
    assert wording in verdict["wording"]


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    base = tmp_path_factory.mktemp("fusion")
    pack = make_pack(base / "pack", (40, 10, 20))
    args = argparse.Namespace(pack=str(pack), out_dir=str(base / "out"), raw_dir=str(base / "raw"), code_commit="abc123",
                              epochs=1, batch_size=32, lr=1e-3, weight_decay=1e-4, progress=None, expected_manifest=None)
    mp = pytest.MonkeyPatch()
    mp.setattr(landcover, "BOOTSTRAP", 10)
    original, selection_seen = fusion.predict, []

    def spy(model, name, arrays, stats, idx, *rest, **kwargs):
        if len(idx) == 20:  # test split
            selection_seen.append((base / "out" / "selection.json").exists())
        return original(model, name, arrays, stats, idx, *rest, **kwargs)
    mp.setattr(fusion, "predict", spy)
    yield base, args, fusion.run(args), selection_seen
    mp.undo()


def test_smoke_run_writes_aggregates_only(smoke):
    base, args, result, selection_seen = smoke
    assert selection_seen and all(selection_seen)  # selection recorded before any test prediction
    assert sorted(p.name for p in (base / "out").iterdir()) == ["REPORT.md", "results.json", "selection.json"]
    for path in (base / "out").iterdir():
        assert "simulated cloud" in path.read_text().splitlines()[0 if path.suffix == ".md" else 1]
    saved = json.loads((base / "out" / "results.json").read_text())
    assert set(saved["maps"]) == set(fusion.MODELS) and set(saved["maps"]["late"]) == {"0", "25", "50", "75"}
    assert saved["selected"] in fusion.FUSIONS and saved["gate"]["outcome"] in {"PASS", "FAIL"}
    assert saved["code_commit"] == "abc123"
    assert saved["code_sha256"]["cloud_mask.py"] == hashlib.sha256(Path(cloud_mask.__file__).read_bytes()).hexdigest()
    raw = base / "raw"
    assert np.array_equal(np.load(raw / "test_late_50.npy"),
                          fusion.late(np.load(raw / "test_s2_50.npy"), np.load(raw / "test_s1_50.npy")))
    assert np.load(raw / "test_s2_75.npy").shape == (20, 5)


def test_second_run_and_wrong_pack_stop(smoke, tmp_path):
    _, args, _, _ = smoke
    with pytest.raises(ValueError, match="already holds a run"):
        fusion.run(args)
    with pytest.raises(ValueError, match="not the registered pack"):
        fusion.run(argparse.Namespace(**{**vars(args), "out_dir": str(tmp_path / "o"),
                                         "expected_manifest": fusion.PACK_MANIFEST_SHA256}))
    with pytest.raises(ValueError, match="raw-dir"):
        fusion.run(argparse.Namespace(**{**vars(args), "out_dir": str(tmp_path / "o"), "raw_dir": str(tmp_path / "o/raw")}))


def test_gpu_cell_contract():
    text = (Path(fusion.__file__).parent / "run_fusion_gpu.txt").read_text()
    assert text.splitlines()[0] == "%%bash"
    for needle in ("set -euo pipefail", '-path "*/ben/fusion.py"', "-name MANIFEST.json", "COMMIT", "--code-commit",
                   '--raw-dir "$W/fusion-v1-private"'):
        assert needle in text, needle
    assert text.rstrip().endswith('echo "CELL DONE"')
