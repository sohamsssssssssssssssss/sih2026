"""CONFIDENCE-COUNT-V1 runner (docs/gates/CONFIDENCE-COUNT-V1.md). Standalone: it does not touch the app or router.

  python -m eval.confidence_count score --split val --out confidence-count-v1-private
  python -m eval.confidence_count fit --private confidence-count-v1-private --out results/confidence-count-v1
  python -m eval.confidence_count score --split test --out confidence-count-v1-private
  python -m eval.confidence_count evaluate --private confidence-count-v1-private --out results/confidence-count-v1

Per-row answers and scores stay in the private directory. Only aggregates go under results/.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

from core.counting import MAX_NEW_TOKENS, count_prompt, parse_count

SEED, REPS, BINS = 17, 1000, 15
MIN_ANSWERED, TARGET_ACC = 50, 0.90
CLIP = 1e-12
TEST_ROWS_SHA = "88f5ca233678bc638d29afc2d8b2e1caacc2bbfb0b9f3f6f1ea578b4b6028ffe"
DIOR_ZIP_SHA = "7a386a56ba815333627d89d3b8b372d1af2a07b78955c017530ec62b7f1e0540"
MAC_AGGREGATES = {"exact": 752, "malformed": 13, "present_exact": 272, "absent_exact": 480}
PROMPT_NAMES = {"baseballfield": "baseball field", "basketballcourt": "basketball court", "golffield": "golf field",
                "groundtrackfield": "ground track field", "storagetank": "storage tank", "tenniscourt": "tennis court",
                "trainstation": "train station"}
ROOT = Path(__file__).resolve().parents[1]
VAL_LIST = Path.home() / "Datasets/DIOR-VOC/dior-count-val-seed17-1000.json"
TEST_ROWS = Path.home() / "confidence-count-work/eval-v2.jsonl"
DIOR_ZIP = Path.home() / "Datasets/DIOR-VOC/DIOR-VOC-pinned.zip"
PREFIX = "DIOR-VOC/VOC2007/JPEGImages/"


class Stop(Exception):
    pass


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_path(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------- rows ----------
def prompt_for_class(name):
    """Same text as the frozen test rows: 'How many <name> are in this image? Answer with one integer.'"""
    return count_prompt(PROMPT_NAMES.get(name, name.replace("_", " ")))


def val_rows(path=VAL_LIST):
    pairs = json.loads(Path(path).read_text())["pairs"]
    return [{"image_id": p["image_id"], "image": p["image"], "count": p["expected"], "class": p["class"],
             "prompt": prompt_for_class(p["class"]), "image_sha256": p["image_sha256"]} for p in pairs]


def test_rows(path=TEST_ROWS):
    data = Path(path).read_bytes()
    if sha256_bytes(data) != TEST_ROWS_SHA:
        raise Stop("test rows do not match the frozen V2 rows hash")
    return [json.loads(line) for line in data.splitlines()]


# ---------- score extraction ----------
def number_logprob(token_texts, token_logprobs):
    """Sum of log-probs of the generated tokens whose text contains a digit. None when there is none."""
    picked = [lp for text, lp in zip(token_texts, token_logprobs) if re.search(r"[0-9]", text)]
    return float(sum(picked)) if picked else None


def raw_score(logprob, parseable):
    """exp(sum log-probs); a malformed reply scores 0."""
    return float(np.exp(logprob)) if parseable and logprob is not None else 0.0


def step_logprobs(sequence, scores):
    """Log-softmax of each generation step's scores, at the token that greedy decoding chose."""
    import torch
    return [float(torch.log_softmax(s[0].float(), dim=-1)[int(t)]) for t, s in zip(sequence, scores)]


def generate_scored(model, inputs, max_tokens):
    """Same generate() call as the live path, plus score recording. Returns the new token ids and their log-probs."""
    out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, num_beams=1,
                         return_dict_in_generate=True, output_scores=True)
    new = out.sequences[0, inputs["input_ids"].shape[1]:].cpu()
    return new, step_logprobs(new.tolist(), out.scores)


# ---------- calibration ----------
def log_feature(scores):
    return np.log(np.maximum(np.asarray(scores, float), CLIP))


def platt_fit(scores, correct):
    """Logistic regression of correct on log(score), over rows with score > 0."""
    from sklearn.linear_model import LogisticRegression
    s, y = np.asarray(scores, float), np.asarray(correct, int)
    keep = s > 0
    if len(set(y[keep])) < 2:
        raise Stop("Platt fit needs both correct and wrong rows with a positive score")
    m = LogisticRegression(C=1e6).fit(log_feature(s[keep]).reshape(-1, 1), y[keep])
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def platt_apply(scores, a, b):
    s = np.asarray(scores, float)
    z = a * log_feature(s) + b
    return np.where(s > 0, 1 / (1 + np.exp(-z)), 0.0)


def choose_threshold(conf, correct, target=TARGET_ACC, minimum=MIN_ANSWERED):
    """Lowest threshold t where rows with conf >= t and conf > 0 have accuracy >= target and at least `minimum` rows.
    Returns None when no threshold qualifies (the tool never answers)."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    for t in np.unique(conf[conf > 0]):
        m = (conf >= t) & (conf > 0)
        if m.sum() >= minimum and correct[m].mean() >= target:
            return float(t)
    return None


# ---------- metrics ----------
def equal_mass_ece(conf, correct, ids, bins=BINS):
    """Sort by (confidence, id), stably, then split into `bins` equal-count chunks."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    if len(conf) == 0:
        return 0.0
    order = sorted(range(len(conf)), key=lambda i: (conf[i], ids[i]))
    return float(sum(len(c) / len(conf) * abs(correct[c].mean() - conf[c].mean())
                     for c in np.array_split(np.array(order), bins) if len(c)))


def reliability_bins(conf, correct, ids, bins=BINS):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    order = sorted(range(len(conf)), key=lambda i: (conf[i], ids[i]))
    return [{"n": int(len(c)), "mean_confidence": float(conf[c].mean()), "accuracy": float(correct[c].mean())}
            for c in np.array_split(np.array(order), bins) if len(c)]


def subset_metrics(conf, correct, ids, threshold):
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    answered = (conf >= threshold) & (conf > 0) if threshold is not None else np.zeros(len(conf), bool)
    n = int(answered.sum())
    return {"n": len(conf), "ece": equal_mass_ece(conf, correct, ids), "coverage": n / len(conf) if len(conf) else 0.0,
            "answered": n, "answered_accuracy": float(correct[answered].mean()) if n else 0.0}


def all_metrics(conf, correct, ids, present, threshold):
    conf, correct, present = np.asarray(conf, float), np.asarray(correct, bool), np.asarray(present, bool)
    ids = np.asarray(ids, dtype=object)
    out = {"overall": subset_metrics(conf, correct, ids, threshold)}
    for name, m in (("present", present), ("absent", ~present)):
        out[name] = subset_metrics(conf[m], correct[m], ids[m], threshold)
    return out


def bootstrap(conf, correct, ids, present, image_ids, threshold, reps=REPS, seed=SEED):
    """Resample test images with replacement; every row of a drawn image comes with it. 95% percentile intervals."""
    conf, correct, present = np.asarray(conf, float), np.asarray(correct, bool), np.asarray(present, bool)
    ids, image_ids = np.asarray(ids, dtype=object), np.asarray(image_ids, dtype=object)
    uniq = sorted(set(image_ids))
    rows_of = {u: np.flatnonzero(image_ids == u) for u in uniq}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(reps, len(uniq)))
    keys = [("overall", "ece"), ("overall", "coverage"), ("overall", "answered_accuracy"), ("present", "ece"),
            ("present", "coverage"), ("present", "answered_accuracy"), ("absent", "ece"), ("absent", "coverage"),
            ("absent", "answered_accuracy")]
    vals = {k: [] for k in keys}
    for d in draws:
        idx = np.concatenate([rows_of[uniq[i]] for i in d])
        m = all_metrics(conf[idx], correct[idx], ids[idx], present[idx], threshold)
        for g, k in keys:
            vals[(g, k)].append(m[g][k])
    return {f"{g}.{k}": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for (g, k), v in vals.items()}


def evaluate_gate(metrics, ci):
    """Section 9. (e) is reported, not gated."""
    o, p = metrics["overall"], metrics["present"]
    c = {"a": bool(o["ece"] <= 0.05 and ci["overall.ece"][1] <= 0.08),
         "b": bool(p["ece"] <= 0.08),
         "c": bool(o["answered"] > 0 and o["answered_accuracy"] >= 0.87 and ci["overall.answered_accuracy"][0] >= 0.84),
         "d": bool(o["coverage"] >= 0.30)}
    failed = [k for k, ok in c.items() if not ok]
    return {"conditions": c, "outcome": "PASS" if not failed else "FAIL", "failed": failed,
            "present_mostly_abstains": bool(p["coverage"] < 0.10),
            "ship": ("calibrated confidence and abstention" if not failed else
                     "calibrated confidence only" if set(failed) == {"c", "d"} else
                     "abstention only" if set(failed) == {"a", "b"} else "nothing")}


# ---------- determinism check ----------
def aggregates(raw_texts, gold):
    gold = np.asarray(gold)
    parsed = [parse_count(t) for t in raw_texts]
    ok = np.array([p is not None and p == g for p, g in zip(parsed, gold)])
    return {"exact": int(ok.sum()), "malformed": int(sum(p is None for p in parsed)),
            "present_exact": int(ok[gold > 0].sum()), "absent_exact": int(ok[gold == 0].sum())}


def determinism_check(file_sha, expected_sha, raw_texts, gold, expected=MAC_AGGREGATES):
    """Hash match first; else the exact V2-Mac aggregates; else STOP."""
    if file_sha == expected_sha:
        return {"passed": True, "method": "prediction-file hash", "file_sha256": file_sha}
    agg = aggregates(raw_texts, gold)
    if agg == expected:
        return {"passed": True, "method": "exact aggregates", "aggregates": agg, "file_sha256": file_sha}
    return {"passed": False, "method": "none", "aggregates": agg, "file_sha256": file_sha}


# ---------- model run ----------
def scored_predict(shared, image, prompt, max_tokens):
    """The live SharedQwenMPS.predict path with score recording. Returns (reply, logprob over number tokens)."""
    import torch
    with shared._lock:
        shared.prepare(("counting",))
        model, processor = shared._model, shared._processor
        model.set_adapter("counting")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[chat], images=[image], return_tensors="pt").to("mps")
        with torch.inference_mode():
            new, lps = generate_scored(model, inputs, max_tokens)
        reply = processor.batch_decode(new[None], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        texts = [processor.tokenizer.decode([int(t)], skip_special_tokens=False) for t in new.tolist()]
        del inputs
        torch.mps.empty_cache()
    return reply, new.tolist(), number_logprob(texts, lps)


def load_image(zf, row, verify_sha):
    from io import BytesIO
    from PIL import Image
    from models.grounding_adapter import TRAINED_SIZE
    data = zf.read(PREFIX + row["image"])
    if verify_sha and sha256_bytes(data) != verify_sha:
        raise Stop(f"image {row['image']} does not match its recorded hash")
    with Image.open(BytesIO(data)) as src:
        image = src.convert("RGB")
    return image if image.size == TRAINED_SIZE else image.resize(TRAINED_SIZE, Image.BICUBIC)  # as in CountingModel.infer


def cmd_score(a):
    import os
    from zipfile import ZipFile
    from models import mac_adapters
    rows = val_rows() if a.split == "val" else test_rows()
    if a.limit:
        rows = rows[: a.limit]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if sha256_path(DIOR_ZIP) != DIOR_ZIP_SHA:
        raise Stop("DIOR zip hash mismatch")
    for var in (mac_adapters.BASE_ENV, mac_adapters.ADAPTERS["counting"].env):
        if not os.environ.get(var):
            raise Stop(f"set {var}")
    shared = mac_adapters.SHARED_MPS
    scored, plain = out / f"{a.split}-scored.jsonl", out / f"{a.split}-adapter-real.jsonl"
    t0 = time.time()
    with ZipFile(DIOR_ZIP) as zf, scored.open("x") as fs, plain.open("x") as fp:
        for n, row in enumerate(rows, 1):
            image = load_image(zf, row, row.get("image_sha256"))
            reply, ids, lp = scored_predict(shared, image, row["prompt"], MAX_NEW_TOKENS)
            if a.identity_check and n <= a.identity_check:  # plain path, no score extraction: tokens must match
                plain_reply = shared.predict("counting", [image], row["prompt"], MAX_NEW_TOKENS, clean_up=False)
                if plain_reply != reply:
                    raise Stop(f"score extraction changed the reply for {row['image_id']}: {plain_reply!r} vs {reply!r}")
            ok = parse_count(reply) is not None
            fs.write(json.dumps({"image_id": row["image_id"], "prompt": row["prompt"], "raw_text": reply, "token_ids": ids, "logprob": lp,
                                 "score": raw_score(lp, ok)}) + "\n")
            fp.write(json.dumps({"image_id": row["image_id"], "raw_text": reply}) + "\n")
            if n % 50 == 0:
                fs.flush(); fp.flush()
                print(f"{a.split} {n}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    print("done", a.split, len(rows), f"{time.time() - t0:.0f}s", "plain sha256", sha256_path(plain))


def read_scored(path, rows):
    """Pair each scored record with its row by position, checking the row id (image_id, plus prompt when recorded).
    Looking up by image_id alone mis-pairs the rows of an image that appears twice with different classes."""
    recs = [json.loads(line) for line in Path(path).read_text().splitlines()]
    if len(recs) != len(rows):
        raise Stop(f"{path}: {len(recs)} records for {len(rows)} rows")
    for rec, row in zip(recs, rows):
        if rec["image_id"] != row["image_id"] or ("prompt" in rec and rec["prompt"] != row["prompt"]):
            raise Stop(f"{path}: record for {rec['image_id']} is out of order")
    return recs, [parse_count(rec["raw_text"]) == row["count"] for rec, row in zip(recs, rows)]


def code_commit():
    import subprocess
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def cmd_fit(a):
    rows = val_rows()
    recs, correct = read_scored(Path(a.private) / "val-scored.jsonl", rows)
    scores = [r["score"] for r in recs]
    coef_a, coef_b = platt_fit(scores, correct)
    conf = platt_apply(scores, coef_a, coef_b)
    t = choose_threshold(conf, correct)
    m = subset_metrics(conf, np.array(correct), [r["image_id"] for r in rows], t)
    sel = {"gate": "docs/gates/CONFIDENCE-COUNT-V1.md", "platt": {"coef": coef_a, "intercept": coef_b},
           "threshold": t, "val": {"rows": len(rows), "accuracy": float(np.mean(correct)), "coverage": m["coverage"],
                                   "answered": m["answered"], "answered_accuracy": m["answered_accuracy"]},
           "inputs": {"val_list_sha256": sha256_path(VAL_LIST), "val_scored_sha256": sha256_path(Path(a.private) / "val-scored.jsonl"),
                      "code_sha256": {"confidence_count.py": sha256_path(Path(__file__))}},
           "code_commit": a.code_commit or code_commit()}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(sel, indent=1))
    print(json.dumps(sel, indent=1))


def cmd_evaluate(a):
    rows = test_rows()
    priv, out = Path(a.private), Path(a.out)
    sel = json.loads((out / "selection.json").read_text())
    mac = json.loads((ROOT / "results/counting/v2-mac/scores.json").read_text())
    expected_sha = mac["provenance"]["arm_prediction_sha256"]["adapter-real"]
    recs, correct = read_scored(priv / "test-scored.jsonl", rows)
    det = determinism_check(sha256_path(priv / "test-adapter-real.jsonl"), expected_sha,
                            [r["raw_text"] for r in recs], [r["count"] for r in rows])
    if not det["passed"]:
        (out / "DETERMINISM-FAIL.md").write_text(
            "# CONFIDENCE-COUNT-V1: determinism check FAILED\n\nThe re-run test answers did not reproduce the V2-Mac "
            f"prediction file hash or its exact aggregates.\n\n- file sha256: `{det['file_sha256']}`\n- expected: `{expected_sha}`\n"
            f"- aggregates: {det['aggregates']} (expected {MAC_AGGREGATES})\n\nNo calibration metrics were computed.\n")
        raise Stop("determinism check failed; no calibration metrics computed")
    conf = platt_apply([r["score"] for r in recs], sel["platt"]["coef"], sel["platt"]["intercept"])
    ids = [r["image_id"] for r in rows]
    present = [r["count"] > 0 for r in rows]
    thr = sel["threshold"]
    metrics = all_metrics(conf, correct, ids, present, thr)
    ci = bootstrap(conf, correct, ids, present, ids, thr)
    gate = evaluate_gate(metrics, ci)
    bins = {"overall": reliability_bins(conf, correct, ids),
            "present": reliability_bins(conf[np.array(present)], np.array(correct)[present], np.array(ids, dtype=object)[present]),
            "absent": reliability_bins(conf[~np.array(present)], np.array(correct)[~np.array(present)], np.array(ids, dtype=object)[~np.array(present)])}
    res = {"title": "CONFIDENCE-COUNT-V1: counting confidence on DIOR (not India)", "gate": gate, "determinism": det,
           "metrics": metrics, "ci95": ci, "reliability_bins": bins, "selection": sel,
           "test_rows_sha256": TEST_ROWS_SHA, "code_commit": a.code_commit or code_commit(),
           "code_sha256": {"confidence_count.py": sha256_path(Path(__file__))}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "REPORT.md").write_text(report(res))
    plot(bins, out / "reliability.png")
    print(json.dumps({"gate": gate, "metrics": metrics, "ci95": ci}, indent=1))


def report(r):
    m, ci, g = r["metrics"], r["ci95"], r["gate"]
    f = lambda k: f"[{ci[k][0]:.3f}, {ci[k][1]:.3f}]"
    lines = [f"# {r['title']}", "", f"**{g['outcome']}**" + (f" (failed: {', '.join(g['failed'])})" if g["failed"] else ""),
             f"Determinism check: {r['determinism']['method']}.", "", "| Rows | n | ECE | Coverage | Answered accuracy |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for k in ("overall", "present", "absent"):
        lines.append(f"| {k} | {m[k]['n']} | {m[k]['ece']:.4f} {f(k + '.ece')} | {m[k]['coverage']:.3f} {f(k + '.coverage')} "
                     f"| {m[k]['answered_accuracy']:.3f} {f(k + '.answered_accuracy')} |")
    lines += ["", f"Platt: a = {r['selection']['platt']['coef']:.4f}, b = {r['selection']['platt']['intercept']:.4f}; "
              f"threshold = {r['selection']['threshold']}.", "",
              f"Present rows mostly abstained (coverage below 0.10): {g['present_mostly_abstains']}.", ""]
    return "\n".join(lines)


def plot(bins, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for k in ("overall", "present", "absent"):
        ax.plot([b["mean_confidence"] for b in bins[k]], [b["accuracy"] for b in bins[k]], "o-", label=k)
    ax.set_xlabel("mean confidence"); ax.set_ylabel("accuracy")
    ax.set_title("Counting reliability, DIOR (not India), 15 equal-mass bins")
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=120)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("--split", choices=("val", "test"), required=True)
    s.add_argument("--out", required=True); s.add_argument("--limit", type=int); s.add_argument("--identity-check", type=int, default=0)
    f = sub.add_parser("fit"); f.add_argument("--private", required=True); f.add_argument("--out", required=True); f.add_argument("--code-commit")
    e = sub.add_parser("evaluate"); e.add_argument("--private", required=True); e.add_argument("--out", required=True); e.add_argument("--code-commit")
    a = ap.parse_args(argv)
    try:
        {"score": cmd_score, "fit": cmd_fit, "evaluate": cmd_evaluate}[a.cmd](a)
    except Stop as exc:
        sys.exit(f"STOP: {exc}")


if __name__ == "__main__":
    main()
