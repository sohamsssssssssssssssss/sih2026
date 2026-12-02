"""Compare the preregistered Mac adapter runtime with the sealed Kaggle eval rows."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import resource
import statistics
import tarfile
import threading
import time
from zipfile import ZipFile

from PIL import Image

from core.counting import MAX_NEW_TOKENS, count_prompt, parse_count
from core.grounding import GROUNDING_MAX_TOKENS, GROUNDING_PROMPT, parse_box
from models.mac_adapters import ADAPTERS, PREREGISTRATION, SHARED_MPS, fingerprint, parity_passes, sha256_file

GROUNDING_PACK = "d995c51dd7a3581045b38e9bc55243f18ffe3448d42cbc3f1da721e8416dce96"
GROUNDING_MANIFEST = "0feb52a6f339d2c4404c6cc8022550593f569ae52de2b78a2c832c67a046f292"
GROUNDING_REFERENCE = "1850a59ee354cb68c46cb9f0a98470f0ebc34630e5107e1f7ea3589c52512e88"
COUNTING_ROWS = "88f5ca233678bc638d29afc2d8b2e1caacc2bbfb0b9f3f6f1ea578b4b6028ffe"
COUNTING_REFERENCE = "fcac24f818eaef149d2f2e93798fa2e4d2342314f36d9a579d84d2b842ab4c13"
COUNTING_PACK = "035adab38dd1a1a3ebba097f38351f282ae7c6a0b751b3bcd8d9477b5f3cb53b"
DIOR_ZIP = "7a386a56ba815333627d89d3b8b372d1af2a07b78955c017530ec62b7f1e0540"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows_from(data):
    return [json.loads(line) for line in data.splitlines()]


def verified(path, digest):
    require(sha256_file(path) == digest, f"Checksum mismatch for {path.name}.")
    return path


def sample(rows, *, row_key, stratum, strata):
    grouped = defaultdict(list)
    ids = set()
    for row in rows:
        row_id = row[row_key]
        require(row_id not in ids, "Duplicate frozen row ID.")
        ids.add(row_id)
        grouped[stratum(row)].append(row)
    require(set(grouped) == set(strata), "Unexpected strata in frozen rows.")
    for label in strata:
        def order(row):
            row_id = row[row_key]
            return sha256(f"17:mac-parity:{row_id}".encode()).digest(), row_id

        group = sorted(grouped[label], key=order)
        require(len(group) >= 100, "Frozen stratum has fewer than 100 rows.")
        yield from group[:100]


def join(rows, reference, key):
    index = {row[key]: row for row in reference}
    require(len(index) == len(reference), "Duplicate Kaggle row ID.")
    require({row[key] for row in rows} == index.keys(), "Frozen rows and Kaggle outputs differ.")
    return index


def grounding_inputs(args, stack):
    pack = args.grounding_pack
    if pack.is_dir():
        manifest = json.loads(verified(pack / "MANIFEST.json", GROUNDING_MANIFEST).read_bytes())
        files = {item["file"]: item for item in manifest}

        def read(name):
            path = (pack / name).resolve()
            require(path.is_relative_to(pack.resolve()) and name in files, "Unexpected grounding pack member.")
            data = path.read_bytes()
            pin = files[name]
            require(len(data) == pin["bytes"] and sha256(data).hexdigest() == pin["sha256"],
                    "Extracted grounding pack file checksum mismatch.")
            return data
    else:
        read = stack.enter_context(ZipFile(verified(pack, GROUNDING_PACK))).read
    rows = [row for row in rows_from(read("items.jsonl")) if (row["split"], row["task"]) == ("eval", "grounding")]
    source = rows_from(verified(args.grounding_reference, GROUNDING_REFERENCE).read_bytes())
    index = join(rows, source, "id")
    ids = sample(rows, row_key="id", stratum=lambda r: r["dataset"], strata=("dior-rsvg", "vrsbench"))
    cases = []
    for row in ids:
        ref = index[row["id"]]
        require(ref["dataset"] == row["dataset"] and ref["donor_id"] == row["id"]
                and parse_box(ref["raw_text"]) == ref["box"], "Invalid grounding reference record.")
        cases.append((row, ref["raw_text"], row["image"]))
    return cases, read


def counting_inputs(args, stack):
    rows = rows_from(verified(args.counting_rows, COUNTING_ROWS).read_bytes())
    source = rows_from(verified(args.counting_reference, COUNTING_REFERENCE).read_bytes())
    index = join(rows, source, "image_id")
    chosen = sample(rows, row_key="image_id", stratum=lambda r: r["count"] > 0, strata=(True, False))
    archive = args.counting_pack
    if archive.suffix.lower() == ".zip":
        archive = stack.enter_context(ZipFile(verified(archive, DIOR_ZIP)))
        read = archive.read
        prefix = "DIOR-VOC/VOC2007/JPEGImages/"
    else:
        archive = stack.enter_context(tarfile.open(verified(archive, COUNTING_PACK), "r:"))

        def read(name):
            with archive.extractfile(name) as stream:
                return stream.read()

        prefix = "images/"
    cases = [(row, index[row["image_id"]]["raw_text"], prefix + row["image"]) for row in chosen]
    if args.counting_folder:
        read_archive = read

        def read(name):
            data = (args.counting_folder / Path(name).name).read_bytes()
            require(data == read_archive(name), "Local counting image differs from the sealed source.")
            return data

    return cases, read


def iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    intersection = (max(0, min(a[2], b[2]) - max(a[0], b[0]))
                    * max(0, min(a[3], b[3]) - max(a[1], b[1])))
    return intersection / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection)


def outcome(task, mac, reference, gold):
    if task == "counting":
        return mac == reference, parse_count(mac) == gold, parse_count(reference) == gold
    mac, reference = parse_box(mac), parse_box(reference)
    return iou(mac, reference) >= .5, iou(mac, gold) >= .5, iou(reference, gold) >= .5


def run(task, cases, read, memory):
    totals = [0, 0, 0]
    durations = []
    for number, (row, reference, filename) in enumerate(cases, 1):
        with Image.open(BytesIO(read(filename))) as image:
            image = image.convert("RGB")
        if task == "counting":
            prompt, limit, gold = row["prompt"], MAX_NEW_TOKENS, row["count"]
        else:
            prompt, limit, gold = GROUNDING_PROMPT.format(expression=row["expression"]), GROUNDING_MAX_TOKENS, row["gold"]
        start = time.monotonic()
        reply = SHARED_MPS.predict(task, [image], prompt, limit, clean_up=False if task == "counting" else None)
        durations.append(time.monotonic() - start)
        memory()
        totals = [a + int(b) for a, b in zip(totals, outcome(task, reply, reference, gold), strict=True)]
        if number % 10 == 0:
            print(f"{task} {number}/{len(cases)}", flush=True)
    result = dict(zip(("agreement_hits", "mac_accuracy_hits", "kaggle_accuracy_hits"), totals, strict=True))
    result.update(rows=len(cases), median_seconds=statistics.median(durations),
                  mean_seconds=statistics.mean(durations), adapter_sha256=ADAPTERS[task].weight,
                  receipt_sha256=ADAPTERS[task].receipt,
                  kaggle_rows_sha256=COUNTING_REFERENCE if task == "counting" else GROUNDING_REFERENCE)
    result["verdict"] = "PASS" if parity_passes(task, result) else "FAIL"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("counting", "grounding", "both"), required=True)
    for name in ("grounding-pack", "grounding-reference", "counting-pack", "counting-rows",
                 "counting-reference", "counting-folder"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = ("grounding", "counting") if args.task == "both" else (args.task,)
    for task in tasks:
        fields = ("pack", "reference", "rows") if task == "counting" else ("pack", "reference")
        if any(getattr(args, f"{task}_{field}") is None for field in fields):
            parser.error(f"{task} needs the pinned pack, reference and frozen rows as documented.")
    if args.output.exists():
        parser.error("Choose a new aggregate output path.")

    import torch

    with ExitStack() as stack:
        inputs = {task: (grounding_inputs if task == "grounding" else counting_inputs)(args, stack) for task in tasks}
        peak = 0

        def memory():
            nonlocal peak
            peak = max(peak, torch.mps.driver_allocated_memory())

        stop = threading.Event()

        def poll():
            while not stop.wait(.1):
                memory()

        thread = threading.Thread(target=poll, daemon=True)
        thread.start()
        try:
            SHARED_MPS.prepare(tasks)
            memory()
            results = {task: run(task, *inputs[task], memory) for task in tasks}
        finally:
            stop.set()
            thread.join()
        report = {"preregistration": PREREGISTRATION, "runtime": fingerprint(), "tasks": results,
                  "memory": {"both_adapters_loaded": len(tasks) == 2, "sampled_peak_mps_driver_bytes": peak,
                             "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
