"""Train the frozen one-epoch QLoRA counting candidate on one T4."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import random
import re
import tarfile
from time import monotonic

from kaggle.build_counting_pack import MANIFEST_SHA, PACK_NAME, digest, load_rows, require, verify_pack
from kaggle.grounding_qwen_inputs import verify_qwen_directory
from kaggle.train_grounding_adapter import seal_tree, verify_tree
from tools.counting_v1_manifest import prompt_for

REPO = Path(__file__).resolve().parents[1]


def training_text(row):
    count = row["count"]
    require(type(count) is int and count >= 0, "count target must be a non-negative integer")
    return prompt_for(row["class"]), str(count)


def training_schedule(rows, config):
    require(len(rows) == config["train_rows"] and config["epochs"] == 1, "train schedule mismatch")
    ordered = list(rows)
    random.Random(config["seed"]).shuffle(ordered)
    accumulation = config["gradient_accumulation_steps"]
    # Trainer 4.49 resumes in full accumulation windows. Fill the final window with no-op slots.
    ordered.extend([None] * (-len(ordered) % accumulation))
    return ordered, len(ordered) // accumulation


def check_resume(directory, pin, identity):
    require(bool(directory) == bool(pin), "resume directory and pin are both required")
    if directory:
        require(re.fullmatch(r"[0-9a-f]{64}", pin) and verify_tree(directory, pin) == identity,
                "checkpoint identity mismatch")
        require((directory / "trainer_state.json").is_file(), "resume artifact is not a Trainer checkpoint")


class CountingCollator:
    def __init__(self, processor, pack, max_tokens):
        self.processor = processor
        self.pack = pack
        self.max_tokens = max_tokens

    def __call__(self, rows):
        import torch
        from PIL import Image

        require(len(rows) == 1, "expected one row per microbatch")
        if rows[0] is None:
            return {"labels": torch.tensor([[-100]])}
        row = rows[0]
        prompt, answer = training_text(row)
        with self.pack.extractfile(f"images/{row['image']}") as stream:
            with Image.open(BytesIO(stream.read())) as image:
                image = image.convert("RGB")
        message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        prefix = self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        before = self.processor(text=[prefix], images=[image], return_tensors="pt")["input_ids"]
        batch = self.processor(text=[prefix + answer], images=[image], return_tensors="pt")
        ids = batch["input_ids"]
        length = before.shape[1]
        require(length < ids.shape[1] <= self.max_tokens and ids[:, :length].equal(before),
                "assistant token boundary or context mismatch")
        require(self.processor.tokenizer.decode(ids[0, length:]) == answer, "unexpected answer tokens")
        batch["labels"] = ids.clone()
        batch["labels"][:, :length] = -100
        return batch


def run(args, start):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration,
        Trainer, TrainerCallback, TrainingArguments, set_seed,
    )

    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and "T4" in torch.cuda.get_device_name(0), "exactly one visible T4 required")
    config_path = REPO / "kaggle/counting_train_config.json"
    config = json.loads(config_path.read_bytes())
    pins_path = REPO / "kaggle/grounding_qwen_hashes.json"
    pins = json.loads(pins_path.read_bytes())
    verify_qwen_directory(args.qwen_dir, pins)
    rows = load_rows(args.rows)
    identity = {
        "config_sha256": digest(config_path), "train_pack_sha256": args.pack_sha256,
        "manifest_sha256": MANIFEST_SHA, "qwen_pins_sha256": digest(pins_path),
        "trainer_sha256": digest(Path(__file__)),
    }
    check_resume(args.resume, args.resume_receipt_sha256, identity)
    require(not args.output.exists(), "training output already exists")
    set_seed(config["seed"])
    train, steps = training_schedule(rows["train"], config)

    class CountingTrainer(Trainer):
        def _get_train_sampler(self):
            return torch.utils.data.SequentialSampler(self.train_dataset)

        def training_step(self, model, inputs, num_items_in_batch=None):
            if "input_ids" not in inputs:
                return torch.zeros((), device=self.args.device)
            return super().training_step(model, inputs, num_items_in_batch)

    class Checkpoint(TrainerCallback):
        def on_step_end(self, _args, state, control, **kwargs):
            if monotonic() - start >= config["session_seconds"]:
                control.should_save = True
                control.should_training_stop = True
            return control

        def on_save(self, _args, state, control, **kwargs):
            seal_tree(args.output / f"checkpoint-{state.global_step}", identity)

    with tarfile.open(args.pack / PACK_NAME, "r:") as pack:
        verify_pack(pack, args.pack, rows, args.pack_sha256)
        processor = AutoProcessor.from_pretrained(args.qwen_dir, local_files_only=True)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.qwen_dir, local_files_only=True, quantization_config=quant,
            torch_dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa",
        )
        model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(
            r=config["rank"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"],
            target_modules=r"model\.(?:language_model\.)?layers\.\d+\.self_attn\.[qkvo]_proj",
            task_type="CAUSAL_LM",
        ))
        training_args = TrainingArguments(
            output_dir=str(args.output), max_steps=steps, num_train_epochs=config["epochs"],
            per_device_train_batch_size=config["micro_batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            learning_rate=config["learning_rate"], warmup_steps=config["warmup_steps"],
            lr_scheduler_type="cosine", optim="paged_adamw_8bit", fp16=True,
            save_steps=config["save_steps"], save_total_limit=2, logging_steps=10,
            seed=config["seed"], data_seed=config["seed"], remove_unused_columns=False,
            report_to=[], dataloader_num_workers=0,
        )
        model.generation_config.do_sample = config["do_sample"]
        model.generation_config.max_new_tokens = config["max_new_tokens"]
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        trainer = CountingTrainer(model=model, args=training_args, train_dataset=train,
                          data_collator=CountingCollator(processor, pack, config["max_sequence_tokens"]),
                          callbacks=[Checkpoint()])
        trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
        if trainer.state.global_step == steps:
            require(trainer.state.epoch == 1.0, "training did not finish at the first epoch boundary")
            final = args.output / "adapter"
            model.save_pretrained(final, safe_serialization=True)
            model.generation_config.save_pretrained(final)
            seal_tree(final, identity)
            weight = final / "adapter_model.safetensors"
            print(f"FINAL ADAPTER SHA-256 {digest(weight)}", flush=True)
        else:
            checkpoint = args.output / f"checkpoint-{trainer.state.global_step}"
            require((checkpoint / "ARTIFACT.json").is_file(), "resume checkpoint was not sealed")
            print(f"Resume from {checkpoint}", flush=True)



def main():
    start = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "rows", "qwen-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--pack-sha256", required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-receipt-sha256")
    run(parser.parse_args(), start)


if __name__ == "__main__":
    main()
