"""Lazy, offline serving of the exact Counting V2 CUDA adapter."""
from hashlib import file_digest, sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys

from core.counting import (
    COUNTING_TOOL, COUNT_MALFORMED, COUNT_UNSUPPORTED_CLASS, MAX_NEW_TOKENS,
    category_for, count_prompt, parse_count,
)
from models.artifacts import validate_artifact
from models.base import Model, ModelReadiness

BASE_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
ADAPTER_SHA = "d43e6bab402bb521385b5318308a8f507988f858ce7d2e96829360ce3681a579"
RECEIPT_SHA = "6714e0ba41d6474604f35bd31ab8142e8afddc5976f8896a9e23da17bdfcd3b1"
BASE_PINS = Path(__file__).resolve().parents[1] / "configs/counting_qwen_hashes.json"
CUDA_REQUIRED = "Counting is unavailable on this machine. Serve it on a Linux NVIDIA CUDA host with bitsandbytes."
ADAPTER_REQUIRED = "Counting is unavailable. Set SATQUERY_COUNTING_ADAPTER_DIR to the sealed final Kaggle adapter."
BASE_REQUIRED = "Counting is unavailable. Set SATQUERY_QWEN_MODEL_DIR to the pinned Qwen base files."


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_files(directory: Path, pins: dict) -> None:
    files = {path.name for path in directory.iterdir() if path.is_file()}
    if files != pins.keys():
        raise ValueError("Model artifact file list mismatch.")
    for name, pin in pins.items():
        path = directory / name
        if path.stat().st_size != pin["bytes"] or sha256_file(path) != pin["sha256"]:
            raise ValueError("Model artifact file checksum mismatch.")


def verify_adapter(directory: Path) -> None:
    receipt = directory / "ARTIFACT.json"
    payload = receipt.read_bytes()
    if sha256(payload).hexdigest() != RECEIPT_SHA:
        raise ValueError("Counting adapter receipt checksum mismatch.")
    data = json.loads(payload)
    pins = data["files"]
    if pins["adapter_model.safetensors"]["sha256"] != ADAPTER_SHA or "adapter_config.json" not in pins:
        raise ValueError("Counting adapter weight or configuration pin mismatch.")
    verify_files(directory, {**pins, receipt.name: {"bytes": len(payload), "sha256": RECEIPT_SHA}})


class CountingModel(Model):
    name = COUNTING_TOOL
    version = f"Qwen2.5-VL-3B-Instruct@{BASE_REVISION}+counting-v2@{ADAPTER_SHA}"
    isolated = True

    def __init__(self) -> None:
        self._loaded = None

    def readiness(self) -> ModelReadiness:
        if sys.platform != "linux" or not find_spec("torch"):
            return ModelReadiness(False, "CUDA_UNAVAILABLE", CUDA_REQUIRED)
        try:
            import torch

            if not torch.cuda.is_available():
                return ModelReadiness(False, "CUDA_UNAVAILABLE", CUDA_REQUIRED)
        except (ImportError, OSError, RuntimeError):
            return ModelReadiness(False, "CUDA_UNAVAILABLE", CUDA_REQUIRED)
        if any(not find_spec(name) for name in ("bitsandbytes", "transformers", "peft", "accelerate")):
            return ModelReadiness(False, "DEPENDENCY_UNAVAILABLE",
                                  "Counting requires the CUDA serving dependencies, including bitsandbytes and PEFT.")
        adapter = os.environ.get("SATQUERY_COUNTING_ADAPTER_DIR")
        if not adapter or not (Path(adapter) / "ARTIFACT.json").is_file():
            return ModelReadiness(False, "ARTIFACT_UNAVAILABLE", ADAPTER_REQUIRED)
        try:
            verify_adapter(Path(adapter))
        except (OSError, ValueError, KeyError, TypeError):
            return ModelReadiness(False, "ARTIFACT_INVALID",
                                  "Counting is unavailable because the sealed adapter failed checksum verification.")
        if not validate_artifact("qwen2.5vl-3b").available:
            return ModelReadiness(False, "ARTIFACT_UNAVAILABLE", BASE_REQUIRED)
        return ModelReadiness(True)

    def _load(self):
        ready = self.readiness()
        if not ready.available:
            raise RuntimeError(ready.detail)
        base = validate_artifact("qwen2.5vl-3b").path
        adapter = Path(os.environ["SATQUERY_COUNTING_ADAPTER_DIR"])
        if self._loaded is not None and self._loaded[:2] == (base, adapter):
            return self._loaded[2:]
        if base is None:
            raise RuntimeError(BASE_REQUIRED)
        verify_files(base, json.loads(BASE_PINS.read_bytes()))

        import torch
        from peft import PeftModel
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        processor = AutoProcessor.from_pretrained(base, local_files_only=True)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base, quantization_config=quant, torch_dtype=torch.float16, device_map={"": 0},
            attn_implementation="sdpa", local_files_only=True, use_safetensors=True,
        )
        verify_adapter(adapter)
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True).eval()
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        self._loaded = (base, adapter, model, processor)
        return model, processor

    def infer(self, image_paths: list[str], question: str) -> dict:
        category = category_for(question)
        if category is None:
            return {"answer": COUNT_UNSUPPORTED_CLASS, "evidence": [{"outcome": "unsupported_class"}]}
        if len(image_paths) != 1:
            raise ValueError("Counting requires one image.")
        model, processor = self._load()
        import torch
        from PIL import Image

        with Image.open(image_paths[0]) as image:
            rgb = image.convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": count_prompt(category)}]}]
        chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[chat], images=[rgb], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            tokens = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1)
        reply = processor.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)[0]
        count = parse_count(reply)
        evidence = {"type": "counting", "category": category, "adapter_sha256": ADAPTER_SHA,
                    "validation_scope": "DIOR test", "outcome": "malformed" if count is None else "counted"}
        if count is None:
            return {"answer": COUNT_MALFORMED, "evidence": [evidence]}
        return {"answer": f"{count} ({category})", "count": count, "evidence": [evidence]}
