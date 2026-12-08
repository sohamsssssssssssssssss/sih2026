"""Serve the normal Mac Ask backend and record aggregate finale memory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import resource
import subprocess
import threading
import time

from eval.vqa_mac_headroom import HEADROOM_GIB, available_bytes

# Sample fields, in tuple order. Times are wall-clock seconds so a soak driver can join them.
FIELDS = ("time", "available_bytes", "mps_driver_bytes", "mps_current_bytes", "rss_bytes")


def summarize(samples, peak_rss, adapters):
    _, available, driver, current, rss = zip(*samples)
    minimum = min(available)
    return {
        "samples": len(samples),
        "minimum_available_bytes": minimum,
        "headroom_target_bytes": int(HEADROOM_GIB * 2**30),
        "headroom_target_met": minimum >= HEADROOM_GIB * 2**30,
        "sampled_peak_mps_driver_bytes": max(driver),
        "sampled_peak_mps_current_bytes": max(current),
        "sampled_peak_rss_bytes": max(rss),
        "process_peak_rss_bytes": peak_rss,
        "resident_adapters": sorted(adapters),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=Path, help="Optional JSONL of every timestamped sample.")
    args = parser.parse_args()

    import torch
    import uvicorn

    from models.mac_adapters import ROOT, SHARED_MPS, enabled

    for path in (args.output, args.samples):
        if path is not None and path.resolve().is_relative_to(ROOT):
            parser.error("Choose output paths outside the checkout.")
    if not enabled() or not torch.backends.mps.is_available():
        parser.error("Run on Apple MPS with SATQUERY_MAC_ADAPTERS=1.")

    pid = str(os.getpid())

    def sample():
        return (
            time.time(),
            available_bytes(subprocess.check_output(["vm_stat"], text=True)),
            torch.mps.driver_allocated_memory(),
            torch.mps.current_allocated_memory(),
            int(subprocess.check_output(["ps", "-o", "rss=", "-p", pid], text=True)) * 1024,
        )

    samples = [sample()]
    stop = threading.Event()

    def poll():
        while not stop.wait(0.25):
            samples.append(sample())

    with args.output.open("x") as stream, ThreadPoolExecutor(max_workers=1) as executor:
        sampler = executor.submit(poll)
        try:
            uvicorn.run("backend.main:app", host="127.0.0.1", port=8000)
        finally:
            stop.set()
            sampler.result()
            samples.append(sample())
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            report = summarize(samples, rss, SHARED_MPS._adapters)
            payload = json.dumps(report, indent=2)
            stream.write(payload + "\n")
            if args.samples is not None:
                with args.samples.open("x") as rows:
                    rows.writelines(json.dumps(dict(zip(FIELDS, row))) + "\n" for row in samples)
            print(payload)


if __name__ == "__main__":
    main()
