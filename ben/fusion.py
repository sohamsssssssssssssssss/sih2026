"""FUSION-V1: S1+S2 land-cover fusion against S2-only under simulated cloud (docs/gates/FUSION-V1.md).

  python ben/fusion.py --pack DIR --out-dir results/fusion-v1 --raw-dir OUTSIDE/fusion-v1-private --code-commit SHA

--out-dir receives aggregates only. --raw-dir receives per-patch logits and checkpoints: never commit it.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch
from torch import nn

from ben import cloud_mask, landcover

PACK_MANIFEST_SHA256 = "dc9c43adf76103811a579060fae0688ef9b281d610e1d2e27e5e8ee81c1ae876"
TITLE = "FUSION-V1: BigEarthNet land cover under simulated cloud"
GATE = Path(__file__).resolve().parent.parent / "docs/gates/FUSION-V1.md"
TRAIN_SEED = 0
INPUTS = {"s1": ("s1",), "s2": ("s2",), "early": ("s1", "s2"), "mid": ("s1", "s2")}
FUSIONS = ("late", "early", "mid")  # also the tie order
MODELS = ("s2", "s1", *FUSIONS)
SELECT_LEVEL = 50


class MidFusion(nn.Module):
    """Two ResNet-18 encoders, pooled features concatenated into one linear layer."""

    def __init__(self, n_classes):
        super().__init__()
        self.s1, self.s2 = landcover.build_model(2, n_classes), landcover.build_model(4, n_classes)
        self.s1.fc, self.s2.fc = nn.Identity(), nn.Identity()
        self.head = nn.Linear(1024, n_classes)

    def forward(self, x):  # make_batch stacks S1 (2 channels) before S2 (4)
        return self.head(torch.cat([self.s1(x[:, :2]), self.s2(x[:, 2:])], 1))


def build(name, n_classes):
    if name == "mid":
        return MidFusion(n_classes)
    return landcover.build_model({"s1": 2, "s2": 4, "early": 6}[name], n_classes)


def batch(arrays, stats, name, idx, cloudy, device, s1_idx=None):
    """Raw pixels -> simulated cloud on S2 -> the existing runner's normalisation."""
    raw = {}
    if "s1" in INPUTS[name]:
        raw["s1"] = arrays["s1"][idx if s1_idx is None else s1_idx]
    if "s2" in INPUTS[name]:
        raw["s2"] = arrays["s2"][idx] if cloudy is None else cloud_mask.apply(arrays["s2"][idx], cloudy)
    return landcover.make_batch(raw, stats, np.arange(len(idx)), device)


@torch.no_grad()
def predict(model, name, arrays, stats, idx, rank, level, device, batch_size, s1_idx=None):
    model.eval()
    out = []
    for i in range(0, len(idx), batch_size):
        part = slice(i, i + batch_size)
        cloudy = cloud_mask.mask(rank[part], level / 100) if level and "s2" in INPUTS[name] else None
        x = batch(arrays, stats, name, idx[part], cloudy, device, None if s1_idx is None else s1_idx[part])
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(model(x).float().cpu())
    return torch.cat(out).numpy()


def late(s2_logits, s1_logits):
    return (s2_logits + s1_logits) / 2


def shuffle_source(n, seed=cloud_mask.EVAL_SEED):
    """source[i] is the patch whose S1 patch i receives. One n-cycle, so source[i] != i for n > 1."""
    p = np.random.default_rng(seed).permutation(n)
    source = np.empty(n, np.int64)
    source[p] = np.roll(p, -1)
    return source


def train(name, arrays, stats, labels, tr, va, val_rank, n_classes, device, args):
    random.seed(TRAIN_SEED); np.random.seed(TRAIN_SEED); torch.manual_seed(TRAIN_SEED)
    torch.backends.cudnn.benchmark = False
    model = build(name, n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_fn = nn.BCEWithLogitsLoss()
    order_rng, cloud_rng = np.random.default_rng(TRAIN_SEED), np.random.default_rng([TRAIN_SEED, 1])
    gen = torch.Generator().manual_seed(TRAIN_SEED)
    level = SELECT_LEVEL if "s2" in INPUTS[name] else 0
    best = {"map": -1.0}
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = tr[order_rng.permutation(len(tr))]
        total = 0.0
        for i in range(0, len(order), args.batch_size):
            idx = np.sort(order[i:i + args.batch_size])
            cloudy = cloud_mask.train_masks(cloud_rng, len(idx)) if "s2" in INPUTS[name] else None
            x = landcover.augment(batch(arrays, stats, name, idx, cloudy, device), gen)
            y = torch.from_numpy(labels[idx]).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x).float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            total += float(loss.detach()) * len(idx)
        sched.step()
        val_logits = predict(model, name, arrays, stats, va, val_rank, level, device, args.batch_size)
        val_map = landcover.macro_map(labels[va], val_logits)[0]
        history.append({"epoch": epoch, "train_loss": total / len(order), "val_macro_map": val_map})
        if val_map > best["map"]:  # strict: a tie keeps the earlier epoch
            best = {"map": val_map, "epoch": epoch, "logits": val_logits,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        landcover.log(args.progress, f"[{name}] epoch {epoch}/{args.epochs} loss {total / len(order):.4f} "
                                     f"val mAP@{level}% {val_map:.4f} best {best['map']:.4f}@{best['epoch']}")
    model.load_state_dict(best["state"])
    return model, best, history


def evaluate_gate(diff, clear, control_ci_low):
    """Section 6 and 7. diff[level] = (fusion - S2, CI low); clear = (fusion mAP, S2 mAP) at 0% cloud."""
    conditions = {
        "a": bool(diff[50][0] > 0 and diff[50][1] > 0),
        "b": bool(diff[75][0] > 0 and diff[75][1] > 0),
        "c": bool(clear[0] >= clear[1] - 0.01),
        "d": bool(control_ci_low <= 0),
    }
    a, b, c, d = conditions.values()
    failed = [k for k, ok in conditions.items() if not ok]
    if not failed:
        wording = "SAR fusion beats S2-only under simulated cloud (all four conditions pass)"
    elif b and c and d and not a:
        wording = "SAR helps only above 50% simulated cloud (tested at 75%)"
    elif not d or (not a and not b):
        wording = "no gain from SAR under simulated cloud"
    else:
        wording = "failed condition(s) under simulated cloud: " + ", ".join(failed)
    return {"conditions": conditions, "outcome": "FAIL" if failed else "PASS", "wording": wording}


def write_json(path, payload):
    path.write_text(json.dumps({"title": TITLE, **payload}, indent=2, allow_nan=False) + "\n")


def report(result):
    lines = [f"# {TITLE}", "", f"**{result['gate']['outcome']}**: {result['gate']['wording']}.",
             f"Selected fusion variant: {result['selected']}.", "", "## Test macro mAP, simulated cloud (95% CI)", "",
             "| Model | " + " | ".join(f"{lv}%" for lv in cloud_mask.LEVELS) + " |",
             "| --- |" + " ---: |" * len(cloud_mask.LEVELS)]
    for name in MODELS:
        cells = (result["maps"][name][str(lv)] for lv in cloud_mask.LEVELS)
        lines.append(f"| {name} | " + " | ".join(f"{c['macro_map']:.4f} [{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}]" for c in cells) + " |")
    lines += ["", "## Fusion minus S2-only, simulated cloud (95% CI)", "",
              "| Variant | " + " | ".join(f"{lv}%" for lv in cloud_mask.LEVELS) + " |",
              "| --- |" + " ---: |" * len(cloud_mask.LEVELS)]
    for name in FUSIONS:
        cells = (result["differences"][name][str(lv)] for lv in cloud_mask.LEVELS)
        role = "selected" if name == result["selected"] else "secondary"
        lines.append(f"| {name} ({role}) | " + " | ".join(f"{c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]" for c in cells) + " |")
    control = result["control"]
    lines += ["", f"Shuffled-S1 control at 75% simulated cloud, minus S2-only: {control['diff']:+.4f} "
                  f"[{control['ci95'][0]:+.4f}, {control['ci95'][1]:+.4f}].", ""]
    return "\n".join(lines)


def run(args):
    t0 = time.time()
    pack, out, raw = Path(args.pack), Path(args.out_dir).resolve(), Path(args.raw_dir).resolve()
    if raw == out or out in raw.parents:
        raise ValueError("STOP: --raw-dir must not be inside --out-dir (per-patch files are never committed)")
    if (out / "selection.json").exists() or (out / "results.json").exists():
        raise ValueError(f"STOP: {out} already holds a run; test is evaluated once")
    manifest_sha = landcover.verify_manifest(pack)
    if args.expected_manifest and manifest_sha != args.expected_manifest:
        raise ValueError(f"STOP: pack manifest {manifest_sha} is not the registered pack")
    gate_sha = landcover.sha256(GATE)
    out.mkdir(parents=True, exist_ok=True); raw.mkdir(parents=True, exist_ok=True)

    arrays, labels, classes, splits, sel = landcover.load_pack(pack, "s1s2")
    tr, va, te = (splits[s] for s in landcover.SPLITS)
    stats = landcover.train_stats(arrays, tr)  # clean train pixels
    landcover.log(args.progress, "building validation and test masks")
    val_rank = cloud_mask.patch_ranks(sel.patch_id.to_numpy()[va])
    test_rank = cloud_mask.patch_ranks(sel.patch_id.to_numpy()[te])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models, val_logits, training = {}, {}, {}
    for name in INPUTS:
        model, best, history = train(name, arrays, stats, labels, tr, va, val_rank, len(classes), device, args)
        torch.save({"state_dict": best["state"], "model": name, "classes": classes, "preprocess_stats": stats},
                   raw / f"{name}.pt")
        models[name], val_logits[name] = model, best["logits"]
        training[name] = {"best_epoch": best["epoch"], "best_val_macro_map": best["map"], "history": history,
                          "parameters": sum(p.numel() for p in model.parameters())}
    val_logits["late"] = late(val_logits["s2"], val_logits["s1"])
    val50 = {name: landcover.macro_map(labels[va], val_logits[name])[0] for name in FUSIONS}
    selected = max(FUSIONS, key=val50.get)  # max keeps the first on a tie
    write_json(out / "selection.json", {"selected": selected, "val_macro_map_at_50": val50, "tie_order": list(FUSIONS),
                                        "best_epochs": {k: v["best_epoch"] for k, v in training.items()}})
    landcover.log(args.progress, f"selected {selected} on validation; evaluating test")

    logits = {name: {} for name in MODELS}
    s1_test = predict(models["s1"], "s1", arrays, stats, te, test_rank, 0, device, args.batch_size)
    for level in cloud_mask.LEVELS:
        for name in ("s2", "early", "mid"):
            logits[name][level] = predict(models[name], name, arrays, stats, te, test_rank, level, device, args.batch_size)
        logits["s1"][level] = s1_test
        logits["late"][level] = late(logits["s2"][level], s1_test)
    source = shuffle_source(len(te))
    if selected == "late":
        shuffled = late(logits["s2"][75], s1_test[source])
    else:
        shuffled = predict(models[selected], selected, arrays, stats, te, test_rank, 75, device, args.batch_size,
                           s1_idx=te[source])

    y = labels[te]
    point = lambda z: landcover.macro_map(y, z)[0]
    resamples = lambda z: landcover.bootstrap_maps(y, z, len(y))  # reseeds 17 each call, so draws are paired
    boots, maps = {}, {name: {} for name in MODELS}
    for name in MODELS:
        for level in cloud_mask.LEVELS:
            boots[name, level] = boots["s1", 0] if name == "s1" and level else resamples(logits[name][level])
            maps[name][str(level)] = {"macro_map": point(logits[name][level]), "ci95": landcover.ci95(boots[name, level])}
        landcover.log(args.progress, f"bootstrap done: {name}")
    differences = {name: {str(lv): {"diff": maps[name][str(lv)]["macro_map"] - maps["s2"][str(lv)]["macro_map"],
                                    "ci95": landcover.ci95(boots[name, lv] - boots["s2", lv])}
                          for lv in cloud_mask.LEVELS} for name in FUSIONS}
    control = {"level": 75, "model": selected, "diff": point(shuffled) - maps["s2"]["75"]["macro_map"],
               "ci95": landcover.ci95(resamples(shuffled) - boots["s2", 75])}
    verdict = evaluate_gate({lv: (differences[selected][str(lv)]["diff"], differences[selected][str(lv)]["ci95"][0]) for lv in (50, 75)},
                            (maps[selected]["0"]["macro_map"], maps["s2"]["0"]["macro_map"]), control["ci95"][0])

    private = {"test_idx.npy": te, "test_labels.npy": y.astype(np.uint8), "control_shuffled.npy": shuffled}
    private.update({f"test_{name}_{lv}.npy": logits[name][lv] for name in MODELS for lv in cloud_mask.LEVELS})
    for file, array in private.items():
        np.save(raw / file, array)
    config = {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
              "optimizer": "AdamW", "schedule": "cosine", "loss": "BCEWithLogits", "train_seed": TRAIN_SEED,
              "eval_seed": cloud_mask.EVAL_SEED, "batch_order_rng": [TRAIN_SEED], "train_mask_rng": [TRAIN_SEED, 1],
              "bootstrap_reps": landcover.BOOTSTRAP, "levels": list(cloud_mask.LEVELS), "fill_dn": cloud_mask.FILL_DN,
              "sigma": cloud_mask.SIGMA, "train_max_coverage": cloud_mask.TRAIN_MAX_COVERAGE}
    result = {"selected": selected, "gate": verdict, "maps": maps, "differences": differences, "control": control,
              "val_macro_map_at_50": val50, "training": training, "preprocess_stats": stats,
              "n": {"train": len(tr), "validation": len(va), "test": len(te)},
              "classes_skipped_no_test_positive": int((y.sum(0) == 0).sum()),
              "config": config, "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
              "code_commit": args.code_commit, "gate_sha256": gate_sha, "manifest_sha256": manifest_sha,
              "code_sha256": {Path(m.__file__).name: landcover.sha256(m.__file__) for m in (cloud_mask, landcover)}
                             | {"fusion.py": landcover.sha256(__file__)},
              "private_sha256": {file: landcover.sha256(raw / file) for file in private},
              "runtime_s": time.time() - t0, "torch_version": torch.__version__, "python": platform.python_version(),
              "device": str(device) + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")}
    write_json(out / "results.json", result)
    (out / "REPORT.md").write_text(report(result))
    landcover.log(args.progress, f"DONE {verdict['outcome']}: {verdict['wording']}")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pack", required=True); p.add_argument("--out-dir", required=True); p.add_argument("--raw-dir", required=True)
    p.add_argument("--code-commit", required=True)
    p.add_argument("--epochs", type=int, default=30); p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--progress")
    args = p.parse_args(argv)
    args.expected_manifest = PACK_MANIFEST_SHA256
    return run(args)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        if str(exc).startswith("STOP"):
            sys.exit(str(exc))
        raise
