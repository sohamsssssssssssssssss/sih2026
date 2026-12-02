"""Run a frozen counting evaluation and write private predictions and aggregate scores."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from kaggle.build_counting_pack import MANIFEST_SHA, PACK_NAME, build, digest, load_rows, require, verify_pack
from kaggle.grounding_qwen_inputs import find_qwen_directory, verify_qwen_directory
from kaggle.run_grounding_baselines import DINO_SHA, REPO
from kaggle.train_grounding_adapter import RECEIPT, verify_tree
from tools.counting_v1_manifest import PROMPT_NAMES, prompt_for
from tools.counting_v2_manifest import V2_MANIFEST_SHA, load_eval_rows
from tools.score_counting_v1 import DINO, FILES, QWEN, donors_for, score_files
from tools.score_grounding_v1 import iou

TRAIN_COMMIT = "4bd4e0c94dca2b887ab688cab40af9f96fac0593"
PACK_SHA = "f1d669bf9f0e34839979c0df6a1d56463477d3d725fc79a14d1efbeed37bf991"
ADAPTER_RECEIPT_SHA = "6714e0ba41d6474604f35bd31ab8142e8afddc5976f8896a9e23da17bdfcd3b1"
ADAPTER_WEIGHT_SHA = "d43e6bab402bb521385b5318308a8f507988f858ce7d2e96829360ce3681a579"
BOX_THRESHOLD, TEXT_THRESHOLD, NMS_IOU = 0.35, 0.25, 0.5


def qwen_input(image, row, condition, donors):
    from PIL import Image

    if condition == "adapter-grey":
        image = Image.new("RGB", image.size, (128, 128, 128))
    category = donors[row["image_id"]] if condition == "adapter-shuffled" else row["class"]
    return image, prompt_for(category)


def unique_mount(root, name, checksum=None):
    matches = [path.parent for path in root.rglob(name)
               if path.is_file() and (checksum is None or digest(path) == checksum)]
    require(len(matches) == 1, f"expected exactly one attached input matching {name} (found {len(matches)})")
    return matches[0]


def verify_adapter(directory, qwen_pins):
    identity = verify_tree(directory, ADAPTER_RECEIPT_SHA)
    require(identity == {
        "config_sha256": digest(REPO / "kaggle/counting_train_config.json"),
        "train_pack_sha256": PACK_SHA,
        "manifest_sha256": MANIFEST_SHA,
        "qwen_pins_sha256": digest(qwen_pins),
        "trainer_sha256": digest(REPO / "kaggle/train_counting_adapter.py"),
    }, "counting adapter training identity mismatch")
    require(digest(directory / "adapter_model.safetensors") == ADAPTER_WEIGHT_SHA,
            "final counting adapter weight mismatch")


def predict_qwen(pack, rows, qwen, adapter, donors, output):
    import torch
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration, set_seed

    set_seed(17)
    processor = AutoProcessor.from_pretrained(qwen, local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        qwen, quantization_config=quant, torch_dtype=torch.float16,
        device_map={"": 0}, attn_implementation="sdpa", local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, adapter, local_files_only=True).eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    def predict(condition, stream):
        for number, row in enumerate(rows, 1):
            with pack.extractfile(f"images/{row['image']}") as source, Image.open(BytesIO(source.read())) as jpeg:
                image, prompt = qwen_input(jpeg.convert("RGB"), row, condition, donors)
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[chat], images=[image], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                tokens = model.generate(**inputs, max_new_tokens=8, do_sample=False, num_beams=1)
            reply = processor.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0]
            record_prediction(stream, row, "raw_text", reply, condition, number, len(rows))

    for condition in QWEN:
        with (output / f"{condition}.jsonl").open("x") as stream:
            if condition == "base-qwen":
                with model.disable_adapter():
                    predict(condition, stream)
            else:
                predict(condition, stream)


def count_kept_boxes(evidence):
    # Match the app's normalized clipping, strict score threshold and stable greedy NMS.
    boxes = []
    for entry in evidence:
        box = entry["coordinates"]
        if entry["confidence"] > BOX_THRESHOLD and box[0] < box[2] and box[1] < box[3]:
            boxes.append(entry)
    kept = []
    for entry in sorted(boxes, key=lambda box: box["confidence"], reverse=True):
        box = entry["coordinates"]
        if all(iou(box, other) <= NMS_IOU for other in kept):
            kept.append(box)
    return len(kept)


def record_prediction(stream, row, field, value, condition, number, total):
    stream.write(json.dumps({"image_id": row["image_id"], field: value}) + "\n")
    if number % 100 == 0 or number == total:
        print(f"{condition}: {number}/{total}", flush=True)


def predict_dino(pack, rows, output):
    import torch
    from models.grounding_dino.model import GroundingDINOModel

    provider = GroundingDINOModel(box_threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD)
    ready = provider.readiness()
    require(ready.available, f"DINO unavailable: {ready.detail}")
    with TemporaryDirectory() as scratch, (output / f"{DINO}.jsonl").open("x") as stream:
        path = Path(scratch) / "image.jpg"
        for number, row in enumerate(rows, 1):
            with pack.extractfile(f"images/{row['image']}") as source:
                path.write_bytes(source.read())
            category = row["class"]
            with torch.inference_mode():
                evidence = provider.infer([str(path)], PROMPT_NAMES.get(category, category.replace("_", " ")))["evidence"]
            record_prediction(stream, row, "count", count_kept_boxes(evidence), DINO, number, len(rows))


def prepare_pack(args, scratch):
    if args.gate == "v1":
        return load_rows(args.rows), unique_mount(args.input_root, PACK_NAME), PACK_SHA, MANIFEST_SHA

    splits = {"eval": load_eval_rows(args.rows)}
    directory = scratch / "counting-v2-pack"
    # The pinned source ZIP and frozen row XML hashes authenticate this newly built pack.
    build(args.source_zip, splits, directory, V2_MANIFEST_SHA)
    return splits, directory, digest(directory / PACK_NAME), V2_MANIFEST_SHA


def run(args):
    import torch

    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and "T4" in torch.cuda.get_device_name(0), "exactly one visible T4 required")
    require(not args.output.exists(), "evaluation output already exists")
    qwen = find_qwen_directory(args.input_root)
    qwen_pins = REPO / "kaggle/grounding_qwen_hashes.json"
    verify_qwen_directory(qwen, json.loads(qwen_pins.read_bytes()))
    adapter = unique_mount(args.input_root, RECEIPT, ADAPTER_RECEIPT_SHA)
    verify_adapter(adapter, qwen_pins)
    require(digest(Path(os.environ["SATQUERY_GROUNDING_CHECKPOINT"])) == DINO_SHA, "DINO checkpoint hash mismatch")
    with TemporaryDirectory() as scratch:
        splits, pack_dir, pack_sha, manifest_sha = prepare_pack(args, Path(scratch))
        rows = splits["eval"]
        donors = donors_for(rows)
        with tarfile.open(pack_dir / PACK_NAME, "r:") as pack:
            verify_pack(pack, pack_dir, splits, pack_sha, manifest_sha)
            args.output.mkdir()
            predict_dino(pack, rows, args.output)
            torch.cuda.empty_cache()
            predict_qwen(pack, rows, qwen, adapter, donors, args.output)

    report = score_files(args.output, rows, gate=args.gate)
    report["provenance"] = {"eval_commit": args.commit, "train_commit": TRAIN_COMMIT,
                            "manifest_sha256": manifest_sha, "pack_sha256": pack_sha,
                            "adapter_receipt_sha256": ADAPTER_RECEIPT_SHA,
                            "adapter_weight_sha256": ADAPTER_WEIGHT_SHA, "dino_sha256": DINO_SHA,
                            "qwen_pins_sha256": digest(qwen_pins)}
    (args.output / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    names = [*(f"{name}.jsonl" for name in FILES), "scores.json"]
    (args.output / "SHA256SUMS").write_text("".join(f"{digest(args.output / name)}  {name}\n" for name in names))
    print(f"Counting {args.gate} verdict: {report['verdict']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input-root", "rows", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--gate", choices=("v1", "v2"), default="v1")
    parser.add_argument("--source-zip", type=Path)
    args = parser.parse_args()
    if (args.gate == "v2") != (args.source_zip is not None):
        parser.error("--source-zip is required for V2 only")
    run(args)


if __name__ == "__main__":
    main()
