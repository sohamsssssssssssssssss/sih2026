"""Warm the running demo backend before judges arrive: one counting, one grounding and one VQA question on the tracked
07272.jpg, so the shared base model and both adapters are loaded and the first judge question is fast.

Start the demo first (docs/RUNBOOK.md), then: make warmup
Each request carries X-SatQuery-Source: warmup, so its trace records say source=warmup. Exits 0 only if all three
paths answered; prints WARM at the end. It loads only what these questions route to (no B13, change or fusion model).
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

from eval.demo_check import DIOR_SCENE, Client

HEADERS = {"Content-Type": "application/json", "X-SatQuery-Source": "warmup"}
QUESTIONS = (
    ("counting", "How many ships are in this image?"),
    ("grounding", "Locate a yellow ship."),
    ("vqa", "Are there boats visible in the image?"),
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    args = parser.parse_args(argv)
    client = Client(args.api)
    try:
        urllib.request.urlopen(client.api + "/health", timeout=5).close()
    except (urllib.error.URLError, OSError) as error:
        print(f"NOT WARM: backend not reachable at {client.api} ({error}). Start the demo first (docs/RUNBOOK.md).")
        return 2
    scene = client.upload(DIOR_SCENE, "aerial")
    failed = 0
    for path, question in QUESTIONS:
        body = json.dumps({"question": question, "scene_ref": scene}).encode()
        started = time.monotonic()
        answer = client.call("/ask", body, HEADERS)
        seconds = time.monotonic() - started
        tool = (answer.get("primary") or {}).get("tool")
        ok = answer.get("status") != "refused"  # a refusal means the path did not run, so nothing was loaded
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'}  {path:<9} {seconds:6.2f} s  {answer.get('status')}  {tool}  {answer.get('text')!r}")
    print("WARM" if not failed else f"NOT WARM: {failed} path(s) refused")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
