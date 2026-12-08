"""Record or compare raw Mac adapter outputs to prove a runtime change is output-identical.

record: runs the 200 frozen parity rows (100+100 grounding, 100+100 counting, same sample as
eval.mac_adapter_parity) and the three soak questions on data/demo/grounding/07272.jpg through
the live model wrappers, and writes raw replies plus a memory breakdown. Output holds restricted
per-row replies, so it must live outside the checkout.
compare: exits 1 unless two recordings have byte-identical replies, and prints every difference.
"""
import argparse
from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SOAK_IMAGE = ROOT / "data/demo/grounding/07272.jpg"
SOAK = (("counting", "How many ships are in this image?"), ("grounding", "Locate a yellow ship."),
        ("vqa", "Are there boats visible in the image?"))


def differences(a, b):
    found = []
    for section in ("grounding", "counting", "soak"):
        left, right = a[section], b[section]
        for key in sorted(left.keys() | right.keys()):
            if left.get(key) != right.get(key):
                found.append({"section": section, "key": key, "before": left.get(key), "after": right.get(key)})
    return found


def memory_breakdown(model):
    import torch

    params = {id(p): p for p in model.parameters()}.values()
    embed = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    return {"parameter_bytes": sum(p.numel() * p.element_size() for p in params),
            "parameter_dtypes": sorted({str(p.dtype) for p in params}),
            "parameter_devices": sorted({str(p.device) for p in params}),
            "requires_grad_parameters": sum(p.requires_grad for p in params),
            "tied_embeddings_share_storage": embed.data_ptr() == head.data_ptr(),
            "mps_current_bytes": torch.mps.current_allocated_memory(),
            "mps_driver_bytes": torch.mps.driver_allocated_memory()}


def record(args):
    import torch
    from PIL import Image

    from eval import mac_adapter_parity as parity
    from models.counting import CountingModel
    from models.grounding_adapter import GroundingAdapter
    from models.mac_adapters import SHARED_MPS
    from models.qwen_vl.model import QwenVLModel
    from core.counting import MAX_NEW_TOKENS
    from core.grounding import GROUNDING_MAX_TOKENS, GROUNDING_PROMPT
    from core.tools.base import yes_no_answer

    started = time.monotonic()
    SHARED_MPS.prepare(("grounding", "counting"))
    load_seconds = time.monotonic() - started
    report = {"load_seconds": load_seconds, "after_load": memory_breakdown(SHARED_MPS._model),
              "load_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    peak = {"driver": 0, "current": 0}

    def note():
        peak["driver"] = max(peak["driver"], torch.mps.driver_allocated_memory())
        peak["current"] = max(peak["current"], torch.mps.current_allocated_memory())

    replies = {"grounding": {}, "counting": {}}
    with ExitStack() as stack:
        for task in ("grounding", "counting"):
            cases, read = (parity.grounding_inputs if task == "grounding" else parity.counting_inputs)(args, stack)
            for row, _, filename in cases:
                with Image.open(BytesIO(read(filename))) as image:
                    image = image.convert("RGB")
                if task == "counting":
                    key, reply = row["image_id"], SHARED_MPS.predict(
                        task, [image], row["prompt"], MAX_NEW_TOKENS, clean_up=False)
                else:
                    key, reply = row["id"], SHARED_MPS.predict(
                        task, [image], GROUNDING_PROMPT.format(expression=row["expression"]), GROUNDING_MAX_TOKENS)
                replies[task][key] = reply
                note()
            print(f"{task}: {len(replies[task])} rows", flush=True)
    soak = {}
    path = [str(SOAK_IMAGE)]
    for kind, question in SOAK:
        if kind == "counting":
            soak[question] = CountingModel().infer(path, question, declared_aerial=True)
        elif kind == "grounding":
            soak[question] = GroundingAdapter().infer(path, question, declared_aerial=True)
        else:
            raw = QwenVLModel().infer(path, question)["answer"]
            soak[question] = {"raw": raw, "answer": yes_no_answer(question, raw)}
        note()
    soak = json.loads(json.dumps(soak))  # tuples and lists compare the same once serialised
    report.update(grounding=replies["grounding"], counting=replies["counting"], soak=soak,
                  run_peak_mps_driver_bytes=peak["driver"], run_peak_mps_current_bytes=peak["current"],
                  after_run=memory_breakdown(SHARED_MPS._model),
                  process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  seconds=time.monotonic() - started)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    summary = {k: v for k, v in report.items() if k not in ("grounding", "counting")}
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record")
    for name in ("grounding-pack", "grounding-reference", "counting-pack", "counting-rows", "counting-reference"):
        rec.add_argument(f"--{name}", type=Path, required=True)
    rec.add_argument("--output", type=Path, required=True)
    cmp = sub.add_parser("compare")
    cmp.add_argument("before", type=Path)
    cmp.add_argument("after", type=Path)
    args = parser.parse_args()
    if args.command == "compare":
        diff = differences(*(json.loads(p.read_text()) for p in (args.before, args.after)))
        print(json.dumps({"identical": not diff, "differences": diff}, indent=2))
        return 0 if not diff else 1
    if args.output.resolve().is_relative_to(ROOT):
        parser.error("Per-row replies are restricted: write them outside the checkout.")
    args.counting_folder = None
    record(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
