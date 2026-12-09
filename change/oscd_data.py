"""CHANGE-V2 data: OSCD archive -> private pack (docs/gates/CHANGE-V2.md section 2 and Amendment 1).

Labels: cm.tif holds 1 = no change, 2 = change. Any other value stops the run. cm.png is never read.
The pack is licensed CC BY-NC-SA material: build it outside the repo and never publish it.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

BANDS = ("B02", "B03", "B04", "B08")
SEED = 17
N_TRAIN, N_TEST, N_VAL = 14, 10, 3


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def label_from_tif(raw):
    """TIF 1 -> 0 (no change), 2 -> 1 (change); anything else is an error."""
    raw = np.asarray(raw)
    bad = np.setdiff1d(np.unique(raw), [1, 2])
    if bad.size:
        raise ValueError(f"STOP: label values {bad.tolist()} are not in {{1, 2}}")
    return (raw == 2).astype(np.uint8)


def load_label(tif_path):
    import rasterio
    with rasterio.open(tif_path) as r:
        return label_from_tif(r.read(1))


def read_split(root):
    root = Path(root)
    tr = (root / "images/train.txt").read_text().strip().split(",")
    te = (root / "images/test.txt").read_text().strip().split(",")
    if len(tr) != N_TRAIN or len(te) != N_TEST:
        raise ValueError(f"STOP: expected {N_TRAIN} train and {N_TEST} test cities, found {len(tr)} and {len(te)}")
    return tr, te


def validation_cities(train_names):
    """Gate section 2: seed 17 over the sorted train names."""
    return sorted(np.random.default_rng(SEED).choice(sorted(train_names), N_VAL, replace=False).tolist())


def city_files(root, city, split):
    root = Path(root)
    bands = [root / f"images/{city}/imgs_{t}_rect/{b}.tif" for t in (1, 2) for b in BANDS]
    label = next((root / f"{split}_labels/{city}/cm").glob("*-cm.tif"))
    return bands, label, root / f"images/{city}/dates.txt"


def read_city(root, city, split):
    import rasterio
    bands, label_path, _ = city_files(root, city, split)
    arrs = []
    for p in bands:
        with rasterio.open(p) as r:
            arrs.append(r.read(1))
    shapes = {a.shape for a in arrs}
    label = load_label(label_path)
    if shapes != {label.shape}:
        raise ValueError(f"STOP: {city} band shapes {shapes} differ from label {label.shape}")
    return np.stack(arrs[:4]), np.stack(arrs[4:]), label


def build_pack(root, out_dir):
    """Write <out>/<city>.npz and MANIFEST.json. Normalisation stats use the non-validation train cities only."""
    root, out = Path(root), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train, test = read_split(root)
    val = validation_cities(train)
    fit = [c for c in train if c not in val]
    cities, s, ss, n = {}, np.zeros(4), np.zeros(4), 0
    for split, names in (("train", train), ("test", test)):
        for c in sorted(names):
            t1, t2, y = read_city(root, c, split)
            if c in fit:
                for t in (t1, t2):
                    f = t.astype(np.float64).reshape(4, -1)
                    s += f.sum(1); ss += (f ** 2).sum(1)
                n += 2 * y.size
            np.savez_compressed(out / f"{c}.npz", t1=t1, t2=t2, label=y)
            dates = dict(l.split(": ") for l in city_files(root, c, split)[2].read_text().strip().splitlines())
            cities[c] = {"split": "validation" if c in val else split, "shape": list(y.shape), "total_px": int(y.size),
                         "change_px": int(y.sum()), "dates": dates, "sha256": sha256_file(out / f"{c}.npz")}
    mean = s / n
    std = np.sqrt(ss / n - mean ** 2)
    manifest = {"bands": list(BANDS), "label_encoding": "cm.tif 1=no change 2=change -> 0/1", "val_cities": val,
                "norm_fit_cities": sorted(fit), "norm": {"mean": mean.tolist(), "std": std.tolist()},
                "train_txt_sha256": sha256_file(root / "images/train.txt"), "test_txt_sha256": sha256_file(root / "images/test.txt"),
                "cities": cities}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest


def load_pack(pack, verify=True):
    """Return (manifest, {city: (t1, t2, label)}). Stops when a file hash differs from the manifest."""
    pack = Path(pack)
    manifest = json.loads((pack / "MANIFEST.json").read_text())
    data = {}
    for c, info in manifest["cities"].items():
        if verify and sha256_file(pack / f"{c}.npz") != info["sha256"]:
            raise ValueError(f"STOP: {c}.npz does not match the manifest hash")
        z = np.load(pack / f"{c}.npz")
        data[c] = (z["t1"], z["t2"], z["label"])
    return manifest, data


def normalise(x, norm):
    mean = np.asarray(norm["mean"], np.float32)[:, None, None]
    std = np.asarray(norm["std"], np.float32)[:, None, None]
    return (x.astype(np.float32) - mean) / std
