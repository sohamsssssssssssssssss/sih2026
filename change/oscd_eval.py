"""CHANGE-V2 baselines, metrics, bootstrap and gate (docs/gates/CHANGE-V2.md sections 3 to 7)."""
import numpy as np

SEED, REPS = 17, 1000


def counts(pred, label):
    pred, label = np.asarray(pred, bool), np.asarray(label, bool)
    return np.array([(pred & label).sum(), (pred & ~label).sum(), (~pred & label).sum()], np.int64)  # tp, fp, fn


def f1(c):
    tp, fp, fn = c
    return 0.0 if 2 * tp + fp + fn == 0 else float(2 * tp / (2 * tp + fp + fn))


def iou(c):
    tp, fp, fn = c
    return 0.0 if tp + fp + fn == 0 else float(tp / (tp + fp + fn))


def cva(t1, t2):
    return np.sqrt(((t1 - t2) ** 2).sum(0))


def diff_gray(t1, t2):
    return np.abs(t1.mean(0) - t2.mean(0))


def otsu(values, bins=256):
    """Otsu threshold on a 256-bin histogram; returns the upper edge of the best lower class."""
    hist, edges = np.histogram(np.asarray(values).ravel(), bins=bins)
    p = hist / hist.sum()
    w0 = np.cumsum(p)
    mu = np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    var = (mu[-1] * w0 - mu) ** 2 / np.maximum(w0 * (1 - w0), 1e-12)
    return float(edges[1:][int(np.argmax(var[:-1]))])


def percentile_grid(values):
    return np.percentile(np.concatenate([np.ravel(v) for v in values]), np.arange(5, 1000, 1) / 10)  # 0.5 .. 99.9 step 0.1


def best_threshold(scores, labels, grid):
    """Max pooled F1 over grid. Ties keep the lowest threshold."""
    best, bt = -1.0, None
    for t in grid:
        v = f1(sum(counts(s > t, y) for s, y in zip(scores, labels)))
        if v > best:
            best, bt = v, float(t)
    return bt, best


def sweep_probability(probs, labels):
    """Gate section 4: thresholds 0.01..0.99 step 0.01 on pooled F1. Ties keep the lowest."""
    return best_threshold(probs, labels, np.round(np.arange(1, 100) / 100, 2))


def bootstrap_diff(model_counts, base_counts, reps=REPS, seed=SEED):
    """City-cluster bootstrap of pooled F1(model) - F1(baseline). counts: (n_cities, 3). Returns (point, lo, hi)."""
    m, b = np.asarray(model_counts), np.asarray(base_counts)
    idx = np.random.default_rng(seed).integers(0, len(m), size=(reps, len(m)))
    d = np.array([f1(m[i].sum(0)) - f1(b[i].sum(0)) for i in idx])
    return f1(m.sum(0)) - f1(b.sum(0)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def evaluate_gate(diff, ci_low, identity_fracs, swap_agreement, model_f1, prior_f1):
    """Section 7. All four conditions are required."""
    c = {"a": bool(diff > 0 and ci_low > 0),
         "b": bool(max(identity_fracs) <= 0.01),
         "c": bool(swap_agreement >= 0.99),
         "d": bool(model_f1 > prior_f1)}
    return {"conditions": c, "outcome": "PASS" if all(c.values()) else "FAIL", "failed": [k for k, ok in c.items() if not ok]}
