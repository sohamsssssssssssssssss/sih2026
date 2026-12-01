from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

from PIL import Image
import pytest

from kaggle import build_counting_pack as pack
from kaggle.train_counting_adapter import CountingCollator, check_resume, seal_tree, training_schedule, training_text
from tools.counting_v1_manifest import jsonl_bytes


@pytest.fixture
def fixture_pack(tmp_path, monkeypatch):
    rows = {}
    splits = {}
    mirror = tmp_path / "mirror.zip"
    jpeg = BytesIO()
    Image.new("RGB", (800, 800)).save(jpeg, "JPEG")
    with ZipFile(mirror, "w") as archive:
        for split in pack.SPLITS:
            name = f"{split}.jpg"
            xml = f"<annotation><filename>{name}</filename><size><width>800</width><height>800</height></size></annotation>".encode()
            archive.writestr(f"{pack.ROOT}/JPEGImages/{name}", jpeg.getvalue())
            archive.writestr(f"{pack.ROOT}/Annotations/{split}.xml", xml)
            rows[split] = [{"image_id": split, "image": name, "split": split, "class": "ship",
                            "count": 0, "prompt": "How many ship are in this image? Answer with one integer.",
                            "xml_sha256": sha256(xml).hexdigest()}]
            data = jsonl_bytes(rows[split])
            (tmp_path / f"{split}.jsonl").write_bytes(data)
            splits[split] = {"sha256": sha256(data).hexdigest(), "items": 1, "images": 1, "present": 0, "absent": 1}
        archive.writestr(f"{pack.ROOT}/JPEGImages/unused.jpg", jpeg.getvalue())
    manifest = tmp_path / "MANIFEST.json"
    manifest.write_text(json.dumps({"splits": splits}))
    monkeypatch.setattr(pack, "ZIP_BYTES", mirror.stat().st_size)
    monkeypatch.setattr(pack, "ZIP_SHA256", pack.digest(mirror))
    return mirror, manifest, rows


def test_pack_round_trip_and_pins(fixture_pack, tmp_path):
    mirror, manifest, expected = fixture_pack
    pin = pack.digest(manifest)
    rows = pack.load_rows(tmp_path, manifest, pin)
    assert rows == expected
    output = tmp_path / "out"
    pack.build(mirror, rows, output, pin)
    tar_path = output / pack.PACK_NAME
    with tarfile.open(tar_path) as archive:
        pack.verify_pack(archive, output, rows, pack.digest(tar_path), pin)
        assert sorted(archive.getnames()) == ["PACK.json", "images/eval.jpg", "images/select.jpg", "images/train.jpg"]
        with pytest.raises(ValueError, match="tar SHA-256 mismatch"):
            pack.verify_pack(archive, output, rows, "0" * 64, pin)
        (output / "PACK.json").write_text("{}")
        with pytest.raises(ValueError, match="embedded PACK.json mismatch"):
            pack.verify_pack(archive, output, rows, pack.digest(tar_path), pin)
    rows["train"][0]["xml_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="annotation hash mismatch"):
        pack.build(mirror, rows, tmp_path / "bad-xml", pin)
    with mirror.open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="ZIP size or SHA-256"):
        pack.build(mirror, rows, tmp_path / "bad-source", pin)
    (tmp_path / "train.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="train rows hash mismatch"):
        pack.load_rows(tmp_path, manifest, pin)


def test_config_and_targets():
    config = json.loads(Path("kaggle/counting_train_config.json").read_bytes())
    foundation = json.loads(Path("kaggle/grounding_train_config.json").read_bytes())
    foundation.pop("max_steps")
    assert config == dict(foundation, epochs=1, train_rows=4967, do_sample=False, max_new_tokens=8)
    assert [config[name] for name in ("rank", "lora_alpha", "lora_dropout", "learning_rate",
                                     "micro_batch_size", "gradient_accumulation_steps", "seed")] == [
                                         16, 32, 0.05, 0.0001, 1, 8, 17]
    prompt, target = training_text({"class": "trainstation", "count": 12})
    assert prompt == "How many train station are in this image? Answer with one integer."
    assert target == "12"
    for count in (True, "0", -1, 1.0):
        with pytest.raises(ValueError, match="non-negative integer"):
            training_text({"class": "ship", "count": count})
    rows = list(range(4967))
    order, steps = training_schedule(rows, config)
    assert steps == 621 and sorted(order[:-1]) == rows and order[-1] is None
    assert order != rows and training_schedule(rows, config) == (order, steps)


def test_resume_receipt(tmp_path):
    check_resume(None, None, {})
    with pytest.raises(ValueError, match="both required"):
        check_resume(tmp_path, None, {})
    state = tmp_path / "trainer_state.json"
    state.write_text("{}")
    identity = {"train_pack_sha256": "test"}
    pin = pack.digest(seal_tree(tmp_path, identity))
    check_resume(tmp_path, pin, identity)
    with pytest.raises(ValueError, match="identity mismatch"):
        check_resume(tmp_path, pin, {})
    state.write_text('{"global_step": 1}')
    with pytest.raises(ValueError, match="artifact file mismatch"):
        check_resume(tmp_path, pin, identity)


def test_answer_only_collator_on_cpu(fixture_pack, tmp_path):
    torch = pytest.importorskip("torch")
    mirror, manifest, rows = fixture_pack
    output = tmp_path / "out"
    pack.build(mirror, rows, output, pack.digest(manifest))

    class Processor:
        tokenizer = None

        def apply_chat_template(self, messages, **kwargs):
            assert messages[0]["content"][1]["text"] == "How many ship are in this image? Answer with one integer."
            return "prefix"

        def __call__(self, text, images, return_tensors):
            assert images[0].size == (800, 800)
            return {"input_ids": torch.tensor([[11, 12] + ([3] if text == ["prefix0"] else [])])}

        def decode(self, tokens):
            assert tokens.tolist() == [3]
            return "0"

    processor = Processor()
    processor.tokenizer = processor
    with tarfile.open(output / pack.PACK_NAME) as archive:
        collator = CountingCollator(processor, archive, 10)
        assert collator(rows["train"])["labels"].tolist() == [[-100, -100, 3]]
        assert collator([None])["labels"].tolist() == [[-100]]
