"""Lazy, offline serving of the exact Counting V2 CUDA adapter."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys

from core import count_confidence
from core.counting import (
    COUNTING_TOOL, COUNT_MALFORMED, COUNT_UNSUPPORTED_CLASS, MAX_NEW_TOKENS,
    category_for, count_prompt, parse_count, requested_class,
)
from core.adapter_domain import INPUT_REFUSAL, VALIDATED, domain_label
from models import mac_adapters
from models.mac_adapters import sha256_file, verify_files
from models.artifacts import validate_artifact
from models.base import Model, ModelReadiness
from models.grounding_adapter import TRAINED_SIZE

BASE_REVISION = mac_adapters.BASE_REVISION
ADAPTER_SHA = mac_adapters.ADAPTERS["counting"].weight
RECEIPT_SHA = mac_adapters.ADAPTERS["counting"].receipt
BASE_PINS = mac_adapters.BASE_PINS
CUDA_REQUIRED = "Counting is unavailable on this machine. Serve it on a Linux NVIDIA CUDA host with bitsandbytes."
ADAPTER_REQUIRED = "Counting is unavailable. Set SATQUERY_COUNTING_ADAPTER_DIR to the sealed final Kaggle adapter."
BASE_REQUIRED = "Counting is unavailable. Set SATQUERY_QWEN_MODEL_DIR to the pinned Qwen base files."


def verify_adapter(directory: Path) -> None:
    mac_adapters.verify_sealed_adapter(directory, RECEIPT_SHA, ADAPTER_SHA)


class CountingModel(Model):
    name = COUNTING_TOOL
    version = f"Qwen2.5-VL-3B-Instruct@{BASE_REVISION}+counting-v2@{ADAPTER_SHA}"
    @property
    def isolated(self):
        return sys.platform != "darwin"

    def __init__(self) -> None:
        self._loaded = None

    def readiness(self) -> ModelReadiness:
        if sys.platform == "darwin":
            return mac_adapters.mps_readiness("counting")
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

    def infer(self, image_paths: list[str], question: str, *, declared_aerial=False) -> dict:
        category = requested_class(question)
        if category is None:
            return {"answer": COUNT_UNSUPPORTED_CLASS, "evidence": [{"outcome": "unsupported_class"}]}
        if len(image_paths) != 1:
            raise ValueError("Counting requires one image.")
        from PIL import Image

        with Image.open(image_paths[0]) as source:
            if len(source.getbands()) > 3:
                return {"answer": INPUT_REFUSAL, "evidence": []}
            rgb = source.mode == "RGB"
            image = source.convert("RGB")
        # Like grounding, replies drift with input size (40/200 parity rows changed at 1024);
        # V2 and V2-Mac were validated on native 800x800 DIOR tiles, which pass through untouched.
        if image.size != TRAINED_SIZE:
            image = image.resize(TRAINED_SIZE, Image.BICUBIC)
        domain = domain_label(rgb=rgb, declared_aerial=declared_aerial, tested=category_for(question) is not None)
        prompt = count_prompt(category)
        if sys.platform == "darwin":
            ready = self.readiness()
            if not ready.available:
                raise RuntimeError(ready.detail)
            if count_confidence.enabled() and domain == VALIDATED:
                selection = count_confidence.load_selection()  # fails closed on a hash mismatch
                reply, texts, logprobs = mac_adapters.SHARED_MPS.predict(
                    "counting", [image], prompt, MAX_NEW_TOKENS, clean_up=False, with_scores=True)
                decision = count_confidence.decide(parse_count(reply) is not None, texts, logprobs, selection)
                evidence = {"type": "counting", "category": category, "adapter_sha256": ADAPTER_SHA, "domain": domain,
                            "validation_scope": "DIOR test", "outcome": "abstained" if decision["abstain"] else "counted",
                            "abstention": decision["trace"]}
                if decision["abstain"]:
                    return {"answer": count_confidence.LOW_CONFIDENCE, "evidence": [evidence]}
                count = parse_count(reply)
                return {"answer": f"{count} ({category})", "count": count, "evidence": [evidence]}
            reply = mac_adapters.SHARED_MPS.predict("counting", [image], prompt, MAX_NEW_TOKENS, clean_up=False)
        else:
            reply = self._predict_cuda(image, prompt)
        count = parse_count(reply)
        evidence = {"type": "counting", "category": category, "adapter_sha256": ADAPTER_SHA, "domain": domain,
                    "validation_scope": "DIOR test", "outcome": "malformed" if count is None else "counted"}
        if count is None:
            return {"answer": COUNT_MALFORMED, "evidence": [evidence]}
        return {"answer": f"{count} ({category})", "count": count, "evidence": [evidence]}

    def _predict_cuda(self, image, prompt):
        import torch

        model, processor = self._load()
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[chat], images=[image], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            tokens = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1)
        return processor.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)[0]
