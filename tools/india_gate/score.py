"""Score the India land-cover gate v2 once. Without ``--go`` nothing is consumed or predicted.

Order: every check that can fail, then the attempt record, then the predictions, then the metrics
from the saved predictions.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import array_bounds, from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform

from ben.landcover import average_precision_score, ci95
from core.schema import Scene
from core.tools.landcover import BANDS, CLASSES, UNITS, LandcoverTool

from . import adjudicate as adj
from .agree import agreement, cohen_kappa

SEAL_COMMIT = "9e9f79c"
CODE_COMMIT = "610b1037c5fe403c4deb5ddda7d9daf477271cea"
GATE_DOC = "docs/gates/INDIA-LANDCOVER-GATE-V2.md"
# The gate pins the first three; the other two also decide the scores.
PINNED_CODE = ("core/tools/landcover.py", "ben/landcover.py", "backend/fresh_scenes.py",
               "ben/transfer.py", "configs/landcover.json")
CENTRES_SHA = "669f2e3c862dcbb597b988550db4a3a20d103ed1beb8f400f38832db2a61a5c4"
SUBSET_SHA = "ee331b013787709edb5f3dd846c0ec10523af70514a94da07a70fe91a66ac08a"
CHECKPOINT_SHA = "703824bb60e4d61477897f94969bf1abdbbf7621a6149a7f7b56e2c4eb6c85fa"
WORLDCOVER = ("/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
              "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif")
CODES = {"trees": (10, 95), "shrub_grass": (20, 30), "cropland": (40,), "built": (50,), "water": (80,)}
REFERENCE_LINES = {"registered_line": 0.65, "earlier_india_s2_worldcover_map": 0.576}
DRAWS, MIN_REGION, MIN_CLASS = 2000, 30, 10
SIZE = 120


def git(*args):
    return subprocess.check_output(("git", "-C", str(adj.REPO), *args))


def check_code():
    """Sealed gate, pinned code and registered coordinate files; scoring code must be committed."""
    if (adj.REPO / GATE_DOC).read_bytes() != git("show", f"{SEAL_COMMIT}:{GATE_DOC}"):
        raise ValueError("The gate document differs from the sealed commit")
    if git("diff", "--name-only", CODE_COMMIT, "--", *PINNED_CODE):
        raise ValueError(f"Pinned scoring code differs from {CODE_COMMIT[:7]}")
    if adj.sha(adj.CENTRES) != CENTRES_SHA or adj.sha(adj.SUBSET) != SUBSET_SHA:
        raise ValueError("A registered coordinate file has the wrong SHA-256")
    if git("status", "--porcelain", "--", "tools/india_gate", "core", "ben", "backend", "configs"):
        raise ValueError("Commit the scoring code before scoring")
    return {"seal_commit": SEAL_COMMIT, "code_commit": CODE_COMMIT,
            "scorer_commit": git("rev-parse", "HEAD").decode().strip(),
            "gate_sha256": adj.sha(adj.REPO / GATE_DOC),
            "centres_sha256": CENTRES_SHA, "subset_sha256": SUBSET_SHA}


def chip_grid(item_id, lon, lat):
    """The build's 120 x 120 window, rebuilt from the item's UTM zone (the npz keeps no grid).

    Sentinel-2 10 m pixel edges sit on multiples of 10 m, so this matches ``fresh._read_band``.
    """
    match = re.match(r"S2[A-D]_(\d{1,2})[N-X][A-Z]{2}_", item_id)
    if not match:
        raise ValueError(f"Cannot read a northern UTM zone from item ID {item_id!r}")
    crs = CRS.from_epsg(32600 + int(match[1]))
    (x,), (y,) = transform("EPSG:4326", crs, [lon], [lat])
    west = (math.floor(x / 10) - SIZE // 2) * 10
    north = (math.ceil(y / 10) + SIZE // 2) * 10
    return crs, from_origin(west, north, 10, 10)


def worldcover_counts(row, source=WORLDCOVER):
    """Pixels of each class in ESA WorldCover 2021 on the chip grid, and whether it is all mapped."""
    lat, lon = float(row["lat"]), float(row["lon"])
    tile = f"N{int(lat // 3 * 3):02d}E{int(lon // 3 * 3):03d}"
    crs, affine = chip_grid(row["item_id"], lon, lat)
    with rasterio.open(source.format(tile=tile)) as src:
        with WarpedVRT(src, crs=crs, transform=affine, width=SIZE, height=SIZE, nodata=0,
                       resampling=Resampling.nearest) as vrt:
            codes = vrt.read(1)
    return {"full": bool((codes != 0).all()),
            "counts": {name: int(np.isin(codes, CODES[name]).sum()) for name in CLASSES}}


class Predictor:
    """The shipped ``LandcoverTool.run`` in s2 mode with the pinned checkpoint."""

    def __init__(self):
        self.tool = LandcoverTool()
        path = Path(json.loads(self.tool.config_path.read_text())["checkpoints"]["s2"]).expanduser()
        if adj.sha(path) != CHECKPOINT_SHA:
            raise ValueError(f"{path} is not the pinned checkpoint")

    def __call__(self, pixels, row, npz_sha):
        crs, affine = chip_grid(row["item_id"], float(row["lon"]), float(row["lat"]))
        scene = Scene(scene_id=npz_sha, sensor="S2", bands=BANDS["s2"], units=UNITS["s2"], gsd_m=10,
                      crs=crs.to_string(), bounds=array_bounds(SIZE, SIZE, affine), nodata_pct=0,
                      source=row["item_id"])
        result = self.tool.run(scene, None, pixels)
        if result.value.get("mode") != "s2" or result.checkpoint_sha != CHECKPOINT_SHA:
            raise ValueError(f"LandcoverTool failed or used another model: {result.value}")
        return result.value["scores"]


def load_pixels(gate, row):
    path = gate.data / f"{row['chip_id']}.npz"
    if adj.sha(path) != row["npz_sha256"]:
        raise ValueError(f"{path} differs from the build record")
    with np.load(path, allow_pickle=False) as archive:
        pixels = archive["pixels"]
    if pixels.shape != (4, SIZE, SIZE) or pixels.dtype != np.float32 or not np.isfinite(pixels).all():
        raise ValueError(f"{path}: not a finite float32 4 x 120 x 120 chip")
    return pixels


def check_scores(scores):
    if set(scores) != set(CLASSES) or not all(
            isinstance(v, float) and math.isfinite(v) and 0 <= v <= 1 for v in scores.values()):
        raise ValueError(f"Invalid model output: {scores}")
    return scores


def known(rows, chips, name):
    """(chip, 0/1) for the chips whose final call for ``name`` is known."""
    cell = f"{name}_present"
    return [(chip, int(rows[chip][cell])) for chip in chips if rows[chip][cell] in ("0", "1")]


def average_precisions(y, scores):
    """Model AP and class-frequency-prior AP for one class's known rows."""
    prior = np.full(len(y), y.mean())
    return float(average_precision_score(y, scores)), float(average_precision_score(y, prior))


def bootstrap(columns, regions):
    """Paired whole-region bootstrap. ``columns`` holds per class (region, label, score) arrays."""
    rng = np.random.default_rng(17)
    index = [[np.flatnonzero(column[0] == region) for region in regions] for column in columns]
    model, delta = [], []
    for _ in range(DRAWS):
        sample = rng.integers(0, len(regions), len(regions))
        pairs = []
        for (_, y, scores), rows in zip(columns, index):
            take = np.concatenate([rows[i] for i in sample])
            drawn = y[take]
            if not 0 < drawn.sum() < len(drawn):
                break
            pairs.append(average_precisions(drawn, scores[take]))
        if len(pairs) == len(columns):
            ap, prior = np.mean(pairs, axis=0)
            model.append(float(ap))
            delta.append(round(float(ap - prior), 12))  # float noise must not lift a zero above zero
    return model, delta


def verdict(defined, lower):
    if defined * 20 < DRAWS * 19:
        return "INCONCLUSIVE"
    return "PASS" if lower > 0 else "FAIL"


def score_metrics(sam, chips, record, predictions):
    regions = sorted({record[chip]["region"] for chip in chips})
    columns, classes = [], {}
    for name in CLASSES:
        pairs = known(sam, chips, name)
        y = np.array([label for _, label in pairs])
        scores = np.array([predictions[chip][name] for chip, _ in pairs])
        where = np.array([record[chip]["region"] for chip, _ in pairs])
        columns.append((where, y, scores))
        ap, prior = average_precisions(y, scores)
        regional = {}
        for region in regions:
            part = y[where == region]
            if part.sum() >= MIN_CLASS and part.sum() < len(part):
                regional[region] = float(average_precision_score(part, scores[where == region]))
        classes[name] = {"ap": ap, "prior_ap": prior, "prevalence": float(y.mean()), "known": len(y),
                         "positive": int(y.sum()), "negative": int(len(y) - y.sum()),
                         "unknown": len(chips) - len(y), "regional_ap": regional}
    mean = {key: float(np.mean([entry[key] for entry in classes.values()])) for key in ("ap", "prior_ap")}
    model, delta = bootstrap(columns, regions)
    delta_ci = ci95(delta) if delta else None
    return {"per_class": classes, "map": mean["ap"], "prior_map": mean["prior_ap"],
            "delta": mean["ap"] - mean["prior_ap"], "draws": DRAWS, "defined_draws": len(delta),
            "map_ci95": ci95(model) if model else None, "delta_ci95": delta_ci,
            "verdict": verdict(len(delta), delta_ci[0] if delta_ci else 0.0),
            "reference_lines": REFERENCE_LINES,
            "note": "Seven regions: between-region inference has limited precision."}


def worldcover_report(sam, chips, maps):
    full = [chip for chip in chips if maps[chip]["full"]]
    classes = {}
    for name in CLASSES:
        pairs = known(sam, full, name)
        truth = [str(label) for _, label in pairs]
        counts = [maps[chip]["counts"][name] for chip, _ in pairs]
        mapped = [str(int(count * 20 >= SIZE * SIZE)) for count in counts]  # >= 5% of the chip
        y = np.array([label for _, label in pairs])
        classes[name] = {
            "n": len(pairs), "positive": int(y.sum()),
            "agreement": sum(a == b for a, b in zip(truth, mapped)) / len(pairs) if pairs else None,
            "kappa": cohen_kappa(truth, mapped),
            "ap": float(average_precision_score(y, np.array(counts) / SIZE**2)) if y.sum() else None}
    return {"eligible": len(chips), "full_coverage": len(full), "per_class": classes,
            "note": "Map agreement only: WorldCover 2021 v200 legend and year differ from the 2026 labels."}


def cohort(record, sam, aalef):
    """Included chips and per-region flow counts by exclusion reason."""
    chips, flow, scenes = [], {}, []
    for chip, row in record.items():
        region = flow.setdefault(row["region"], Counter(centres=0, included=0))
        region["centres"] += 1
        if row["status"] != "ok":
            region["no_image"] += 1
        else:
            scenes.append({key: row[key] for key in ("chip_id", "item_id", "datetime")})
            flags = [name for name, rows in (("sam", sam), ("aalef", aalef))
                     if chip in rows and rows[chip]["cloud_or_nodata"] == "1"]
            if flags:
                region["excluded_by_" + "_and_".join(flags)] += 1
            else:
                region["included"] += 1
                chips.append(chip)
        try:
            rejected = json.loads(row["reason"] or "[]")
        except ValueError:
            continue
        for entry in rejected["rejected"] if isinstance(rejected, dict) else rejected:
            region["rejected_scene: " + str(entry.get("reason"))] += 1
    return chips, {region: dict(counts) for region, counts in sorted(flow.items())}, scenes


def markdown(report):
    lines = ["# India land-cover gate v2 result", "", f"**{report['verdict']}**"]
    lines += [f"- {reason}" for reason in report.get("reasons", [])]
    if metrics := report.get("metrics"):
        lines += ["", f"mAP {metrics['map']:.4f} (prior {metrics['prior_map']:.4f}); delta {metrics['delta']:.4f}, "
                      f"95% {metrics['delta_ci95']}; defined draws {metrics['defined_draws']}/{DRAWS}.",
                  "Reference lines (descriptive): 0.65 and 0.576.", "",
                  "| class | AP | prior AP | positive | negative | unknown |", "|---|---|---|---|---|---|"]
        lines += [f"| {name} | {c['ap']:.4f} | {c['prior_ap']:.4f} | {c['positive']} | {c['negative']} | {c['unknown']} |"
                  for name, c in metrics["per_class"].items()]
    lines += ["", "Results exclude high-altitude/snow terrain (Leh is dropped). Full numbers: report.json.",
              "Protocol deviations: docs/india-gate/PROTOCOL-DEVIATIONS.md.", ""]
    return "\n".join(lines)


def publish(gate, report):
    """Aggregates only (no individual label): the private copy first, then the repo copy."""
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    for folder in (gate.labels / "score", gate.results):
        adj.create(folder / "report.json", text)
        adj.create(folder / "REPORT.md", markdown(report))


def run(gate=None, *, go=False, predictor=None, worldcover=None):
    gate = gate or adj.Gate()
    if gate.real and (predictor or worldcover):
        raise ValueError("The real cohort only runs the shipped model and the registered map")
    if not gate.real and (gate.record_sha == adj.RECORD_SHA or gate.root.resolve() == adj.REAL_ROOT.resolve()):
        raise ValueError("The real cohort can only be scored from its fixed location and attempt record")
    private = gate.labels / "score"
    outputs = [private / name for name in ("predictions.json", "worldcover.json", "report.json", "REPORT.md")]
    for path in (gate.attempt, *outputs, gate.results / "report.json", gate.results / "REPORT.md"):
        if path.exists():
            raise ValueError(f"Already scored: {path} exists. A new attempt needs a new sealed gate and cohort.")

    report = {"gate": "INDIA-LANDCOVER-GATE-V2", **check_code()}
    record, sam, aalef = adj.load_v1(gate)
    original = agreement(sam, aalef)
    chips, flow, scenes = cohort(record, sam, aalef)
    report |= {"hashes": {"build_record": gate.record_sha, "checkpoint": CHECKPOINT_SHA,
                          "sam_v1": adj.sha(gate.v1 / "sam.csv"), "aalef_v1": adj.sha(gate.v1 / "aalef.csv")},
               "flow_by_region": flow, "source_scenes": scenes, "original_agreement": {
                   **original, "per_class": {name: {k: v for k, v in entry.items() if k != "adjudication_chip_ids"}
                                             for name, entry in original["per_class"].items()}}}

    reasons = [f"INCONCLUSIVE (coverage): {region} has {counts['included']} unexcluded chips, needs {MIN_REGION}"
               for region, counts in flow.items() if counts["included"] < MIN_REGION]
    reasons += [f"INCONCLUSIVE (labelling reliability): {name}" for name in adj.unreliable(original)]
    if not reasons:
        final, clarifications, hashes = adj.load_final(gate, record, sam, aalef, original)
        report["hashes"] |= hashes
        report["adjudication"] = {
            "classes": adj.triggered(original), "reviewed_pairs": dict(Counter(n for _, n in adj.disagreements(original))),
            "clarifications": clarifications,
            "sam_presence_labels_changed": {name: sum(final[c][f"{name}_present"] != sam[c][f"{name}_present"]
                                                      for c in sam) for name in CLASSES}}
        for name in CLASSES:
            counts = Counter(label for _, label in known(final, chips, name))
            if min(counts[1], counts[0]) < MIN_CLASS:
                reasons.append(f"INCONCLUSIVE (class support): {name} has {counts[1]} positives and "
                               f"{counts[0]} negatives, needs {MIN_CLASS} of each")

    if not reasons:
        for chip in chips:
            load_pixels(gate, record[chip])
        predictor = predictor or Predictor()
        # A made-up chip: torch, checkpoint or tool faults show up before the attempt is used.
        probe = {"chip_id": "probe", "item_id": "S2A_43PGQ_probe", "lat": "13", "lon": "77.5"}
        check_scores(predictor(np.full((4, SIZE, SIZE), 500, np.float32), probe, "0" * 64))
        maps = {chip: (worldcover or worldcover_counts)(record[chip]) for chip in chips}
    for folder in (private, gate.results):  # a write that would fail must fail before the attempt
        adj.create(folder / ".writable", "")
        (folder / ".writable").unlink()

    if not go:
        if reasons:
            return {"ready": False, "reasons": reasons, "message": "\n".join([
                "NOT READY TO SCORE. Nothing was consumed.", *reasons,
                "--go would record INCONCLUSIVE and use the single attempt without running the model."])}
        return {"ready": True, "message": "Input checks passed. Nothing was consumed; rerun with --go."}

    started = datetime.now(timezone.utc).isoformat()
    try:
        adj.create(gate.attempt, json.dumps({"started": started, **{k: report[k] for k in ("scorer_commit", "hashes")}},
                                            indent=2) + "\n")
    except FileExistsError:
        raise ValueError(f"Already scored: {gate.attempt} exists") from None
    report["started"] = started
    if reasons:
        report |= {"verdict": "INCONCLUSIVE", "reasons": reasons, "model_run": False}
        publish(gate, report)
        return report

    predictions = {}
    try:
        for chip in chips:
            predictions[chip] = check_scores(predictor(load_pixels(gate, record[chip]), record[chip],
                                                       record[chip]["npz_sha256"]))
        saved = private / "predictions.json"
        adj.create(saved, json.dumps(predictions, indent=2) + "\n")
        report["hashes"]["predictions"] = adj.sha(saved)
        predictions = json.loads(saved.read_text())
        if set(predictions) != set(chips):
            raise ValueError("Missing model output on the frozen analysis set")
        adj.create(private / "worldcover.json", json.dumps(maps, indent=2) + "\n")
        metrics = score_metrics(final, chips, record, predictions)
        report |= {"verdict": metrics.pop("verdict"), "model_run": True, "eligible_chips": len(chips),
                   "metrics": metrics, "worldcover": worldcover_report(final, chips, maps)}
        publish(gate, report)
    except BaseException as error:
        report |= {"verdict": "INVALID RUN", "reasons": [f"{type(error).__name__}: {error}"],
                   "predicted": len(predictions), "eligible_chips": len(chips)}
        report.pop("metrics", None)
        publish(gate, report)
        raise
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--go", action="store_true", help="use the single attempt")
    args = parser.parse_args(argv)
    try:
        report = run(go=args.go)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"STOPPED: {error}\n")
    print(report.get("message") or markdown(report))


if __name__ == "__main__":
    main()
