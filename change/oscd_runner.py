"""CHANGE-V2 runner (docs/gates/CHANGE-V2.md, Amendment 1). The test cities are scored once, after selection.json is written.

  python -m change.oscd_runner build-pack --oscd ~/oscd --out ~/oscd-pack
  python -m change.oscd_runner run --pack PACK --out-dir results/change-v2 --raw-dir change-v2-private --code-commit SHA
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from change import oscd_data as D, oscd_eval as E, siamese as S

TRAIN_SEED, EPOCHS, BATCH, BATCHES_PER_EPOCH, LR, WD, CROP = 0, 60, 16, 64, 1e-3, 1e-4, 96
PACK_FILES = ("oscd_data.py", "oscd_eval.py", "siamese.py", "oscd_runner.py")


def sha_json(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


def baseline_scores(name, t1, t2):
    return E.cva(t1, t2) if name in ("a", "b") else E.diff_gray(t1, t2)


def select_baselines(norm, val):
    """Validation-only: thresholds for b and c, F1 of a, b, c; strongest = highest, ties a then b then c."""
    out, vf = {}, {}
    labels = [norm[c][2] for c in val]
    vf["a"] = E.f1(sum(E.counts(baseline_scores("a", *norm[c][:2]) > E.otsu(baseline_scores("a", *norm[c][:2])), norm[c][2]) for c in val))
    for name in ("b", "c"):
        sc = [baseline_scores(name, *norm[c][:2]) for c in val]
        out[name], vf[name] = E.best_threshold(sc, labels, E.percentile_grid(sc))
    strongest = max("abc", key=lambda k: (vf[k], -"abc".index(k)))
    return {"thresholds": out, "val_f1": vf, "strongest": strongest}


def baseline_map(name, t1, t2, thresholds):
    s = baseline_scores(name, t1, t2)
    return s > (E.otsu(s) if name == "a" else thresholds[name])


def train_model(norm, train, val, device, epochs, progress=None, seed=TRAIN_SEED):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = S.SiameseUNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    tr = [norm[c] for c in train]
    best = {"f1": -1.0}
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for _ in range(BATCHES_PER_EPOCH):
            a, b, y = (z.to(device) for z in S.random_batch(tr, rng, BATCH, CROP))
            with torch.autocast(device, enabled=amp):
                loss = S.loss_fn(model(a, b).float(), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item()
        sched.step()
        probs = [S.predict_city(model, *norm[c][:2], device) for c in val]
        thr, v = E.sweep_probability(probs, [norm[c][2] for c in val])
        history.append({"epoch": ep, "train_loss": tot / BATCHES_PER_EPOCH, "val_f1": v, "val_threshold": thr})
        if v > best["f1"]:  # strict: ties keep the earlier epoch
            best = {"f1": v, "epoch": ep, "threshold": thr, "state": copy.deepcopy(model.state_dict())}
        if progress:
            Path(progress).write_text(json.dumps(history[-1]) + "\n", encoding="utf-8")
    model.load_state_dict(best["state"])
    return model, {"epoch": best["epoch"], "threshold": best["threshold"], "val_f1": best["f1"]}, history


def run(args):
    out, raw = Path(args.out_dir), Path(args.raw_dir)
    out.mkdir(parents=True, exist_ok=True); raw.mkdir(parents=True, exist_ok=True)
    if args.expect_manifest and D.sha256_file(Path(args.pack) / "MANIFEST.json") != args.expect_manifest:
        raise ValueError("STOP: MANIFEST.json is not the registered pack")
    manifest, data = D.load_pack(args.pack)
    val = manifest["val_cities"]
    tr_all = [c for c, i in manifest["cities"].items() if i["split"] in ("train", "validation")]
    train = sorted(c for c in tr_all if c not in val)
    test = sorted(c for c, i in manifest["cities"].items() if i["split"] == "test")
    if not args.small and (len(train) + len(val), len(test)) != (D.N_TRAIN, D.N_TEST):
        raise ValueError("STOP: pack does not have 14 train and 10 test cities")
    if D.validation_cities(tr_all) != val:
        raise ValueError("STOP: validation cities differ from the seed-17 choice")
    norm = {c: (D.normalise(t1, manifest["norm"]), D.normalise(t2, manifest["norm"]), y) for c, (t1, t2, y) in data.items()}
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    config = {"epochs": args.epochs, "batch": BATCH, "batches_per_epoch": BATCHES_PER_EPOCH, "crop": CROP, "lr": LR,
              "weight_decay": WD, "optimizer": "AdamW", "schedule": "cosine", "train_seed": TRAIN_SEED, "eval_seed": E.SEED,
              "p_identical": 0.1, "bootstrap_reps": E.REPS, "val_cities": val}
    t0 = time.time()
    base = select_baselines(norm, val)
    model, chosen, history = train_model(norm, train, val, device, args.epochs, args.progress)
    selection = {"val_cities": val, "baselines": base, "model": chosen, "manifest_sha256": D.sha256_file(Path(args.pack) / "MANIFEST.json"),
                 "config_sha256": sha_json(config)}
    (out / "selection.json").write_text(json.dumps(selection, indent=1))  # before any test evaluation
    torch.save({"model": "SiameseUNet", "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "threshold": chosen["threshold"], "epoch": chosen["epoch"], "norm": manifest["norm"]},
               raw / "change-v2.pt")  # private: never committed

    thr, strongest = chosen["threshold"], base["strongest"]
    rows = {"model": {}, "a": {}, "b": {}, "c": {}, "d": {}}
    ident, agree_n, agree_d = {}, 0, 0
    for c in test:
        t1, t2, y = norm[c]
        p12 = S.predict_city(model, t1, t2, device) > thr
        p21 = S.predict_city(model, t2, t1, device) > thr
        pid = S.predict_city(model, t1, t1, device) > thr
        rows["model"][c] = E.counts(p12, y)
        for k in "abc":
            rows[k][c] = E.counts(baseline_map(k, t1, t2, base["thresholds"]), y)
        rows["d"][c] = E.counts(np.zeros_like(y), y)
        ident[c] = float(pid.mean())
        agree_n += int((p12 == p21).sum()); agree_d += p12.size
        if args.save_maps:
            np.savez_compressed(raw / f"{c}.npz", model=p12)
    pooled = {k: sum(v.values()) for k, v in rows.items()}
    mc, bc = (np.array([rows[k][c] for c in test]) for k in ("model", strongest))
    diff, lo, hi = E.bootstrap_diff(mc, bc)
    swap = agree_n / agree_d
    gate = E.evaluate_gate(diff, lo, list(ident.values()), swap, E.f1(pooled["model"]), E.f1(pooled["d"]))
    result = {"title": "CHANGE-V2: OSCD (non-India cities) change detection", "gate": gate, "selection": selection,
              "pooled": {k: {"f1": E.f1(v), "iou": E.iou(v)} for k, v in pooled.items()},
              "per_city_f1": {k: {c: E.f1(v) for c, v in rows[k].items()} for k in rows},
              "per_city_counts": {k: {c: v.tolist() for c, v in rows[k].items()} for k in rows},
              "strongest_baseline": strongest, "diff_model_minus_strongest": {"point": diff, "ci95": [lo, hi]},
              "identical_pair_change_fraction": ident, "swap_agreement": swap, "history": history, "config": config,
              "config_sha256": selection["config_sha256"], "code_commit": args.code_commit,
              "code_sha256": {f: D.sha256_file(Path(__file__).parent / f) for f in PACK_FILES},
              "gate_sha256": D.sha256_file(Path(args.gate)) if args.gate else None,
              "manifest_sha256": selection["manifest_sha256"], "runtime_s": time.time() - t0,
              "torch_version": torch.__version__, "python": platform.python_version(), "device": device}
    (out / "results.json").write_text(json.dumps(result, indent=1))
    (out / "REPORT.md").write_text(report(result))
    return result


def report(r):
    p, d = r["pooled"], r["diff_model_minus_strongest"]
    lines = [f"# {r['title']}", "", f"**{r['gate']['outcome']}**" + (f" (failed: {', '.join(r['gate']['failed'])})" if r["gate"]["failed"] else ""), "",
             "## Pooled test F1 and IoU, OSCD (non-India cities)", "", "| Method | F1 | IoU |", "| --- | ---: | ---: |"]
    lines += [f"| {k} | {v['f1']:.4f} | {v['iou']:.4f} |" for k, v in p.items()]
    lines += ["", f"Model minus strongest baseline ({r['strongest_baseline']}): {d['point']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"
              " (city-cluster bootstrap over 10 test cities; wide).", "",
              f"Identical-pair change fraction, max over cities: {max(r['identical_pair_change_fraction'].values()):.4f}",
              f"Swap agreement: {r['swap_agreement']:.4f}", "", "## Per-city F1", "",
              "| City | " + " | ".join(r["per_city_f1"]) + " |", "| --- |" + " ---: |" * len(r["per_city_f1"])]
    for c in next(iter(r["per_city_f1"].values())):
        lines.append(f"| {c} | " + " | ".join(f"{r['per_city_f1'][k][c]:.3f}" for k in r["per_city_f1"]) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-pack"); b.add_argument("--oscd", required=True); b.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--pack", required=True); r.add_argument("--out-dir", required=True); r.add_argument("--raw-dir", required=True)
    r.add_argument("--code-commit", required=True); r.add_argument("--epochs", type=int, default=EPOCHS)
    r.add_argument("--expect-manifest"); r.add_argument("--device"); r.add_argument("--progress"); r.add_argument("--gate")
    r.add_argument("--small", action="store_true", help="tests only: skip the 14/10 city check")
    r.add_argument("--save-maps", action="store_true", help="write test maps to --raw-dir (private)")
    a = ap.parse_args(argv)
    if a.cmd == "build-pack":
        m = D.build_pack(a.oscd, a.out)
        print("pack manifest sha256", D.sha256_file(Path(a.out) / "MANIFEST.json"), "val", m["val_cities"])
        return m
    return run(a)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        if str(exc).startswith("STOP"):
            sys.exit(str(exc))
        raise
