"""Run the runbook's 30-question three-path soak unattended and join memory to each question.

Starts the instrumented backend (eval.mac_demo_memory) and the production frontend, drives one
headless Chrome tab through frontend/e2e/soak.spec.ts, then stops both servers.
Writes soak.json (aggregates plus per-question rows) into a new directory outside the checkout.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

from eval.vqa_mac_headroom import available_bytes

ROOT = Path(__file__).resolve().parents[1]
GIB = 2**30
PROFILE = {"SATQUERY_MAC_ADAPTERS": "1", "SATQUERY_MAC_GROUNDING": "1", "SATQUERY_VQA_MLX": "0",
           "SATQUERY_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "PYTORCH_ENABLE_MPS_FALLBACK": "0", "NEXT_TELEMETRY_DISABLED": "1"}
ARTIFACTS = ("SATQUERY_QWEN_MODEL_DIR", "SATQUERY_GROUNDING_ADAPTER_DIR", "SATQUERY_COUNTING_ADAPTER_DIR")


def available():
    return available_bytes(subprocess.check_output(["vm_stat"], text=True))


def wait_for(url, process, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited before {url} responded.")
        try:
            urllib.request.urlopen(url, timeout=2).close()
            return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"{url} did not respond within {seconds}s.")


def window(samples, start, end):
    """Samples taken while a question was in flight, padded by one sample period."""
    chosen = [s for s in samples if start - 0.25 <= s["time"] <= end + 0.25]
    if not chosen:
        return None
    return {"min_available_bytes": min(s["available_bytes"] for s in chosen),
            "max_mps_driver_bytes": max(s["mps_driver_bytes"] for s in chosen),
            "max_mps_current_bytes": max(s["mps_current_bytes"] for s in chosen),
            "max_rss_bytes": max(s["rss_bytes"] for s in chosen)}


def phases(samples, questions, before):
    """Split memory into server start, the cold first question and the warm rest."""
    cold, warm = questions[0], questions[1:]
    result = {"before_servers_available_bytes": before,
              "server_start": window(samples, samples[0]["time"], cold["started"]),
              "cold_first_question": window(samples, cold["started"], cold["ended"]),
              "warm_questions": window(samples, warm[0]["started"], warm[-1]["ended"]) if warm else None}
    overall = min(s["available_bytes"] for s in samples)
    result["minimum_available_bytes"] = overall
    result["server_cost_bytes"] = before - overall
    return result


def latency(questions):
    by_question = {}
    for row in questions[1:]:  # the first question includes the base model load
        by_question.setdefault(row["question"], []).append(row["latency_s"])
    return {"cold_first_question_s": questions[0]["latency_s"],
            "warm": {q: {"n": len(v), "mean_s": sum(v) / len(v), "max_s": max(v)} for q, v in by_question.items()}}


def stop(process, sig):
    if process.poll() is None:
        process.send_signal(sig)
        try:
            process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory outside the checkout.")
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.is_relative_to(ROOT):
        parser.error("Choose an output directory outside the checkout.")
    missing = [name for name in ARTIFACTS if not os.environ.get(name)]
    if missing:
        parser.error(f"Set {', '.join(missing)} as in docs/RUNBOOK.md.")
    if not (ROOT / "frontend/.next/BUILD_ID").is_file():
        parser.error("Build the frontend first (docs/RUNBOOK.md, 'Measure memory after a fresh restart').")
    if subprocess.run(["lsof", "-nP", "-iTCP:3000", "-iTCP:8000", "-sTCP:LISTEN"], capture_output=True).returncode == 0:
        parser.error("Ports 3000 and 8000 must be free.")
    out.mkdir(parents=True)
    env = {**os.environ, **PROFILE}
    env.pop("SATQUERY_ALLOW_MPS", None)

    before = available()
    preflight = {"available_bytes": before, "time": time.time(),
                 "swap": subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip(),
                 "top_rss": subprocess.check_output("ps -axo rss=,comm= | sort -nr | head -15", shell=True, text=True)}
    log = (out / "servers.log").open("w")
    backend = subprocess.Popen([sys.executable, "-m", "eval.mac_demo_memory", "--output", str(out / "memory.json"),
                                "--samples", str(out / "samples.jsonl")], cwd=ROOT, env=env, stdout=log, stderr=log)
    frontend = None
    try:
        wait_for("http://127.0.0.1:8000/api/health", backend, 180)
        frontend = subprocess.Popen(
            ["node", "node_modules/next/dist/bin/next", "start", "--hostname", "127.0.0.1", "--port", "3000"],
            cwd=ROOT / "frontend", env={**env, "SATQUERY_INTERNAL_API_URL": "http://127.0.0.1:8000"},
            stdout=log, stderr=log)
        wait_for("http://127.0.0.1:3000/ask", frontend, 90)
        driver = subprocess.run(
            ["npx", "playwright", "test", "e2e/soak.spec.ts", "--reporter=line"], cwd=ROOT / "frontend",
            env={**env, "SATQUERY_E2E_USE_RUNNING_DEMO": "1", "SATQUERY_SOAK_OUTPUT": str(out / "questions.json"),
                 "SATQUERY_SOAK_ROUNDS": str(args.rounds)})
    finally:
        if frontend is not None:
            stop(frontend, signal.SIGTERM)
        stop(backend, signal.SIGINT)  # SIGINT lets the sampler's finally block write its report
        log.close()

    questions = json.loads((out / "questions.json").read_text()) if (out / "questions.json").exists() else []
    samples = [json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines()]
    for row in questions:
        row["memory"] = window(samples, row["started"], row["ended"])
    report = {"preflight": preflight, "driver_passed": driver.returncode == 0, "questions_answered": len(questions),
              "memory": json.loads((out / "memory.json").read_text()),
              "phases": phases(samples, questions, before) if questions else None,
              "latency": latency(questions) if questions else None,
              "answers": sorted({(r["question"], r["tool"] or "", json.dumps([r["value"], r["evidence"]], sort_keys=True))
                                 for r in questions}),
              "questions": questions}
    (out / "soak.json").write_text(json.dumps(report, indent=2) + "\n")
    summary = {k: report[k] for k in ("driver_passed", "questions_answered", "memory", "phases", "latency", "answers")}
    print(json.dumps(summary, indent=2))
    return 0 if report["driver_passed"] and len(questions) == 3 * args.rounds else 1


if __name__ == "__main__":
    sys.exit(main())
