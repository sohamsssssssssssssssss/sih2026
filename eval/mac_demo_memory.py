"""Serve the normal Mac Ask backend and record aggregate finale memory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import resource
import subprocess
import threading

from eval.vqa_mac_headroom import HEADROOM_GIB, available_bytes


def summarize(samples, peak_rss, adapters):
    minimum = min(available for available, _ in samples)
    return {
        "samples": len(samples),
        "minimum_available_bytes": minimum,
        "headroom_target_bytes": int(HEADROOM_GIB * 2**30),
        "headroom_target_met": minimum >= HEADROOM_GIB * 2**30,
        "sampled_peak_mps_driver_bytes": max(mps for _, mps in samples),
        "process_peak_rss_bytes": peak_rss,
        "resident_adapters": sorted(adapters),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    import uvicorn

    from models.mac_adapters import ROOT, SHARED_MPS, enabled

    if args.output.resolve().is_relative_to(ROOT):
        parser.error("Choose an output path outside the checkout.")
    if not enabled() or not torch.backends.mps.is_available():
        parser.error("Run on Apple MPS with SATQUERY_MAC_ADAPTERS=1.")

    def sample():
        return (
            available_bytes(subprocess.check_output(["vm_stat"], text=True)),
            torch.mps.driver_allocated_memory(),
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
            print(payload)


if __name__ == "__main__":
    main()
