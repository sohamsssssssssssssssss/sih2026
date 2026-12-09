"""A single offline FP16 Qwen model and serialized PEFT adapter selection on Apple MPS."""
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import threading

BASE_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
ROOT = Path(__file__).resolve().parents[1]
BASE_PINS = ROOT / "configs/counting_qwen_hashes.json"
REPORT = ROOT / "results/mac-adapter-parity/REPORT.json"
COUNTING_MAC_SCORES = ROOT / "results/counting/v2-mac/scores.json"
COUNTING_MAC_SCORES_SHA = "b7ac979fd5df3c27a1f622433a48f3c4f13e546d62d3b2172ee675acea7f9e13"
PREREGISTRATION = "ce9e673"
UNAVAILABLE = "Unavailable live; Kaggle-validated results only"
BASE_ENV = "SATQUERY_QWEN_MODEL_DIR"
MPS_ENV = "SATQUERY_MAC_ADAPTERS"


@dataclass(frozen=True)
class Adapter:
    env: str
    weight: str
    receipt: str


ADAPTERS = {
    "counting": Adapter(
        "SATQUERY_COUNTING_ADAPTER_DIR",
        "d43e6bab402bb521385b5318308a8f507988f858ce7d2e96829360ce3681a579",
        "6714e0ba41d6474604f35bd31ab8142e8afddc5976f8896a9e23da17bdfcd3b1",
    ),
    "grounding": Adapter(
        "SATQUERY_GROUNDING_ADAPTER_DIR",
        "59ef1a9264e819a2e882e76163ae4d0cc63190f3aa3ed59ed6f0469c735d27d8",
        "cdf86ddc31b48f48e683dff4f4dc636e1ccc4ea9950c238e16ab92284d3728b0",
    ),
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_files(directory: Path, pins: dict, extras=()) -> None:
    files = {path.name for path in directory.iterdir() if path.is_file()}
    if files - set(extras) != pins.keys():
        raise ValueError("Model artifact file list mismatch.")
    for name, pin in pins.items():
        path = directory / name
        if path.stat().st_size != pin["bytes"] or sha256_file(path) != pin["sha256"]:
            raise ValueError("Model artifact file checksum mismatch.")


def verify_sealed_adapter(directory: Path, receipt_pin: str, weight_pin: str) -> None:
    receipt = directory / "ARTIFACT.json"
    payload = receipt.read_bytes()
    if sha256(payload).hexdigest() != receipt_pin:
        raise ValueError("Adapter receipt checksum mismatch.")
    pins = json.loads(payload)["files"]
    if pins["adapter_model.safetensors"]["sha256"] != weight_pin or "adapter_config.json" not in pins:
        raise ValueError("Adapter weight or configuration pin mismatch.")
    verify_files(directory, {**pins, receipt.name: {"bytes": len(payload), "sha256": receipt_pin}})


def enabled() -> bool:
    return os.environ.get(MPS_ENV) == "1"


def artifact_dir(variable: str) -> Path:
    if not (value := os.environ.get(variable)):
        raise FileNotFoundError(f"Set {variable} to the pinned local artifact directory.")
    return Path(value).resolve(strict=True)


def fingerprint() -> dict:
    import platform

    return {"runtime": "mps-fp16-sdpa", "base_revision": BASE_REVISION,
            "macos": platform.mac_ver()[0], "machine": platform.machine(),
            "versions": {name: version(name) for name in
                         ("torch", "transformers", "accelerate", "peft", "Pillow", "safetensors", "huggingface-hub")}}


def parity_passes(task: str, result: dict) -> bool:
    minimum = 95 if task == "counting" else 90
    n, hits = result["rows"], result["agreement_hits"]
    mac, reference = result["mac_accuracy_hits"], result["kaggle_accuracy_hits"]
    return (all(type(value) is int for value in (n, hits, mac, reference))
            and n == 200 and all(0 <= value <= n for value in (hits, mac, reference))
            and 100 * hits >= minimum * n and 100 * abs(mac - reference) <= 3 * n)


def live_approved(task: str) -> bool:
    try:
        report = json.loads(REPORT.read_bytes())
        result = report["tasks"][task]
        spec = ADAPTERS[task]
        return (report["preregistration"] == PREREGISTRATION and report["runtime"] == fingerprint()
                and result["adapter_sha256"] == spec.weight and result["receipt_sha256"] == spec.receipt
                and result["verdict"] == "PASS" and parity_passes(task, result))
    except (OSError, KeyError, ValueError, TypeError):
        return False


def counting_mac_approved() -> bool:
    try:
        payload = COUNTING_MAC_SCORES.read_bytes()
        if sha256(payload).hexdigest() != COUNTING_MAC_SCORES_SHA:
            return False
        result = json.loads(payload)
        provenance = result["provenance"]
        adapter = ADAPTERS["counting"]
        return (result["verdict"] == "PASS" and result["qwen"]["runtime"] == fingerprint()
                and provenance["adapter_weight_sha256"] == adapter.weight
                and provenance["adapter_receipt_sha256"] == adapter.receipt)
    except (ImportError, OSError, KeyError, ValueError, TypeError):
        return False


def checked_adapter(task: str) -> Path:
    spec = ADAPTERS[task]
    path = artifact_dir(spec.env)
    verify_sealed_adapter(path, spec.receipt, spec.weight)
    return path


def mps_readiness(task: str | None = None):
    from models.base import ModelReadiness

    if not enabled():
        return ModelReadiness(False, "MAC_PROFILE_DISABLED", f"{UNAVAILABLE}. Enable the offline Apple MPS profile.")
    if task == "counting":
        if not counting_mac_approved():
            return ModelReadiness(False, "MAC_VALIDATION_UNAVAILABLE", f"{UNAVAILABLE}. Matching V2-Mac validation is required.")
    elif task and not live_approved(task):
        return ModelReadiness(False, "MAC_PARITY_UNAVAILABLE", f"{UNAVAILABLE}. Mac parity PASS is required.")
    try:
        import torch

        if not torch.backends.mps.is_available():
            return ModelReadiness(False, "MPS_UNAVAILABLE", f"{UNAVAILABLE}. PyTorch cannot access Apple MPS.")
        artifact_dir(BASE_ENV)
        if task:
            checked_adapter(task)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        return ModelReadiness(False, "ARTIFACT_UNAVAILABLE", f"{UNAVAILABLE}. {error}")
    return ModelReadiness(True)


class SharedQwenMPS:
    def __init__(self):
        self._lock = threading.RLock()
        self._model = None
        self._processor = None
        self._base_path = None
        self._adapters = {}

    def _load_base(self, base: Path):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            raise RuntimeError("The Mac adapter runtime requires MPS without CPU fallback.")
        if not torch.backends.mps.is_available():
            raise RuntimeError("Apple MPS is unavailable.")
        verify_files(base, json.loads(BASE_PINS.read_bytes()), extras=("README.md", "LICENSE", ".gitattributes"))
        # Sequential shard transfer avoids accumulating pending MPS allocations.
        os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
        torch.mps.set_per_process_memory_fraction(1.0)
        processor = AutoProcessor.from_pretrained(base, local_files_only=True)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base, dtype=torch.float16, attn_implementation="sdpa",
            local_files_only=True, use_safetensors=True,
        ).to("mps").eval()
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        return model, processor

    def _load_adapter(self, task: str, path: Path):
        from peft import PeftModel, get_peft_model_state_dict
        from safetensors import safe_open
        import torch

        # Transformers 4.49 saved the text stack as model.layers. The shared
        # runtime names the same modules model.language_model.layers.
        prefix = "base_model.model."
        key_mapping = {r"^model\.layers\.": "model.language_model.layers."}
        try:
            if not self._adapters:
                self._model = PeftModel.from_pretrained(
                    self._model, path, adapter_name=task, local_files_only=True, key_mapping=key_mapping,
                ).eval()
            else:
                self._model.load_adapter(path, adapter_name=task, local_files_only=True, key_mapping=key_mapping)
            loaded = get_peft_model_state_dict(self._model, adapter_name=task)
            with safe_open(path / "adapter_model.safetensors", framework="pt", device="cpu") as source:
                expected = {key: key.replace(prefix + "model.layers.", prefix + "model.language_model.layers.", 1)
                            for key in source.keys()}
                if loaded.keys() != set(expected.values()):
                    raise ValueError("Sealed LoRA keys do not match the loaded adapter.")
                for source_key, target_key in expected.items():
                    actual = loaded[target_key].detach().cpu()
                    if not torch.equal(actual, source.get_tensor(source_key).to(actual.dtype)):
                        raise ValueError("Loaded LoRA tensor differs from the sealed artifact.")
        except Exception:
            self._model = None
            self._processor = None
            self._adapters.clear()
            raise

    def prepare(self, tasks=()):
        with self._lock:
            adapter_paths = {task: checked_adapter(task) for task in tasks}
            base = artifact_dir(BASE_ENV)
            if self._model is None:
                self._model, self._processor = self._load_base(base)
                self._base_path = base
            elif self._base_path != base:
                raise RuntimeError("Restart the server after changing the shared base directory.")
            for task, path in adapter_paths.items():
                if task not in self._adapters:
                    self._load_adapter(task, path)
                    self._adapters[task] = path
                elif self._adapters[task] != path:
                    raise RuntimeError("Restart the server after changing an adapter directory.")

    def predict(self, task, images, prompt, max_tokens, *, clean_up=None, with_scores=False):
        import torch

        with self._lock:
            self.prepare((task,) if task else ())
            model, processor = self._model, self._processor
            if task:
                model.set_adapter(task)
            adapter_state = model.disable_adapter() if not task and self._adapters else nullcontext()
            messages = [{"role": "user", "content": [
                *({"type": "image"} for _ in images), {"type": "text", "text": prompt},
            ]}]
            chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[chat], images=images, return_tensors="pt").to("mps")
            with torch.inference_mode(), adapter_state:
                if with_scores:
                    out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, num_beams=1,
                                         return_dict_in_generate=True, output_scores=True)
                    tokens = out.sequences
                else:
                    tokens = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, num_beams=1)
                suffix = tokens[:, inputs.input_ids.shape[1]:].cpu()
            kwargs = {} if clean_up is None else {"clean_up_tokenization_spaces": clean_up}
            reply = processor.batch_decode(suffix, skip_special_tokens=True, **kwargs)[0]
            if with_scores:
                # Same arithmetic as eval/confidence_count.py: log-softmax of each step's scores at the chosen token.
                ids = suffix[0].tolist()
                logprobs = [float(torch.log_softmax(s[0].float(), dim=-1)[t]) for t, s in zip(ids, out.scores)]
                texts = [processor.tokenizer.decode([t], skip_special_tokens=False) for t in ids]
                reply = (reply, texts, logprobs)
            del inputs, tokens
            # Return the allocator's cached blocks between requests (~1.2 GiB after warm-up).
            torch.mps.empty_cache()
            return reply


SHARED_MPS = SharedQwenMPS()
