"""Finale-morning end-to-end check against the running demo servers. Prints PASS/FAIL per item.

Start the demo first (docs/RUNBOOK.md), then: .venv/bin/python -m eval.demo_check
Exits 0 only if every item passes. INFO items are recorded, not asserted.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import urllib.request
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
DIOR_SCENE = ROOT / "data/demo/grounding/07272.jpg"
MULTIBAND = ROOT / "tests/fixtures/punjab-s2.tif"  # 4 bands: B02, B03, B04, B08
NON_DIOR = ROOT / "data/demo/resolution/loveda_LoveDA_images_png_0_gsd1.0.png"
VALIDATED = "validated domain"
UNVERIFIED = "outside tested domain, unverified"
LOW_CONFIDENCE = "Low confidence: count not given."
REFUSAL = "No answer: counting and grounding require optical imagery. SAR and multispectral inputs are unsupported."
COUNT_FORMAT = re.compile(r"^\d+ \([a-z ]+\)$")
YES_NO_FORMAT = re.compile(r"^(Yes(, \d+)?|No)$", re.IGNORECASE)


class Client:
    def __init__(self, api):
        self.api = api.rstrip("/")

    def call(self, path, body=None, headers=None, timeout=600):
        request = urllib.request.Request(self.api + path, data=body, headers=headers or {})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())

    def upload(self, path, modality):
        boundary = uuid4().hex
        body = b"".join([
            f'--{boundary}\r\nContent-Disposition: form-data; name="modality"\r\n\r\n{modality}\r\n'.encode(),
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n".encode(), path.read_bytes(),
            f"\r\n--{boundary}--\r\n".encode()])
        return self.call("/scenes", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})["upload_id"]

    def ask(self, scene, question):
        body = json.dumps({"question": question, "scene_ref": scene}).encode()
        # Marks the trace (config source=demo-check), so finale-morning checks are not taken for judge questions.
        return self.call("/ask", body, {"Content-Type": "application/json", "X-SatQuery-Source": "demo-check"})


def evidence(answer, kind):
    """The tool's own evidence. An abstained count has no primary; its counting evidence is in the answer's evidence."""
    items = (answer.get("primary") or {}).get("evidence") or ([] if answer.get("primary") else answer.get("evidence", []))
    found = [e["summary"] for e in items if e["summary"].get("type") == kind]
    return found[0] if found else {}


def boxes(answer):
    found = []
    for item in (answer.get("primary") or {}).get("evidence", []):
        found += [b["coordinates"] for b in item["summary"].get("boxes", [])]
    return found


def tool(answer):
    return (answer.get("primary") or {}).get("tool")


def adapter_status(domain):
    """Demo uploads are RGB with no cloud metadata and no band statistics, so the cloud and OOD checks cannot run.
    A validated adapter in its validated domain is then checks_not_run; an unverified domain stays low_confidence."""
    return "checks_not_run" if domain == VALIDATED else "low_confidence"


def check_counting(answer, label):
    value = (answer.get("primary") or {}).get("value", {})
    return [("route", tool(answer) == "qwen-counting-v2", tool(answer)),
            ("format", bool(COUNT_FORMAT.match(str(value.get("answer", "")))), value.get("answer")),
            ("label", evidence(answer, "counting").get("domain") == label, evidence(answer, "counting").get("domain")),
            ("status", answer.get("status") == adapter_status(label), answer.get("status"))]


def check_grounding(answer):
    found = boxes(answer)
    inside = len(found) == 1 and all(0 <= c <= 1 for c in found[0]) and found[0][0] < found[0][2] and found[0][1] < found[0][3]
    domain = evidence(answer, "grounding").get("domain")
    return [("route", tool(answer) == "qwen-grounding-v1", tool(answer)),
            ("box inside image", inside, found),
            ("label", domain in (VALIDATED, UNVERIFIED), domain),
            ("status", answer.get("status") == adapter_status(domain), answer.get("status"))]


def check_yes_no(answer):
    text = str((answer.get("primary") or {}).get("value", {}).get("answer", ""))
    checks = [("route", tool(answer) in ("qwen2.5vl-3b", "vqa_b13_mlx"), tool(answer)),
              ("format", bool(YES_NO_FORMAT.match(text)), text),
              ("status", answer.get("status") == "low_confidence", answer.get("status"))]  # VQA tools are unvalidated
    if tool(answer) == "qwen2.5vl-3b":  # base Qwen (SATQUERY_VQA_MLX=0) is never validated: it must say so
        checks.append(("label", evidence(answer, "vqa").get("domain") == UNVERIFIED, evidence(answer, "vqa").get("domain")))
    return checks


def check_declared(answer):
    """Non-DIOR image declared optical aerial: the label follows the declaration. With SATQUERY_COUNT_ABSTAIN=1 the
    count may abstain; then the answer must be the abstention and still carry its domain label."""
    domain = evidence(answer, "counting").get("domain")
    checks = [("status (recorded)", None, answer.get("status")),
              ("label present", domain in (VALIDATED, UNVERIFIED), domain)]
    if answer.get("status") == "abstained_low_confidence":
        checks.insert(1, ("abstention", answer.get("text") == LOW_CONFIDENCE and not answer.get("primary"), answer.get("text")))
    else:
        checks.append(("status", answer.get("status") == adapter_status(domain), answer.get("status")))
    return checks


def check_refused(answer):
    refused = answer.get("status") == "refused" and answer.get("text") == REFUSAL and not answer.get("primary")
    return [("refused", refused, {"status": answer.get("status"), "text": answer.get("text")})]


def items(client):
    dior = client.upload(DIOR_SCENE, "aerial")
    yield "counting on 07272.jpg (optical aerial)", check_counting(client.ask(dior, "How many ships are in this image?"), VALIDATED)
    yield "grounding on 07272.jpg", check_grounding(client.ask(dior, "Locate a yellow ship."))
    yield "yes/no VQA on 07272.jpg", check_yes_no(client.ask(dior, "Are there boats visible in the image?"))
    sar = client.upload(DIOR_SCENE, "sar")
    yield "SAR-declared upload refused", check_refused(client.ask(sar, "How many ships are in this image?"))
    multiband = client.upload(MULTIBAND, "unknown")
    yield "4-band multispectral upload refused", check_refused(client.ask(multiband, "How many ships are in this image?"))
    other = client.upload(NON_DIOR, "unknown")
    yield "non-DIOR upload labelled unverified", check_counting(client.ask(other, "How many vehicles are in this image?"), UNVERIFIED)
    declared = client.upload(NON_DIOR, "aerial")
    answer = client.ask(declared, "How many vehicles are in this image?")
    # The label rules trust the uploader's declaration; there is no learned domain detector.
    yield "non-DIOR upload declared optical aerial", check_declared(answer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--frontend", default="http://127.0.0.1:3000/ask")
    args = parser.parse_args()
    client = Client(args.api)
    failed = 0

    def report(name, checks):
        nonlocal failed
        ok = all(passed is not False for _, passed, _ in checks)
        failed += not ok
        print(f"{'INFO' if all(p is None for _, p, _ in checks) else 'PASS' if ok else 'FAIL'}  {name}")
        for label, passed, seen in checks:
            print(f"      {label}: {'ok' if passed else 'recorded' if passed is None else 'FAILED'} - {json.dumps(seen)}")

    try:
        urllib.request.urlopen(args.frontend, timeout=10).close()
        frontend = True
    except OSError as error:
        frontend = str(error)
    report("frontend serves /ask", [("http 200", frontend is True, frontend)])
    states = {c["capability"]: c for c in client.call("/capabilities")["capabilities"]}
    report("capabilities", [(name, states.get(name, {}).get("available") is True, states.get(name, {}).get("reason"))
                            for name in ("counting", "grounding")])
    for name, checks in items(client):
        report(name, checks)
    print("ALL PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
