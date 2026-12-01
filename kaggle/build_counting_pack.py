"""Build and verify the private JPEG pack for the frozen counting splits."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile
from zipfile import ZipFile

from tools.counting_v1_manifest import CLASSES, ROOT, ZIP_BYTES, ZIP_SHA256, normalise, parse_voc, prompt_for

MANIFEST = Path(__file__).resolve().parents[1] / "results/counting/MANIFEST.json"
MANIFEST_SHA = "80b9f74f8fe515aadc09b65fa9546a49e24ad447be3f54d46ad2c08eb84479a3"
SPLITS = ("train", "select", "eval")
PACK_NAME = "counting-pack.tar"


def require(ok, message):
    if not ok:
        raise ValueError(f"HARD STOP: {message}")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_rows(directory, manifest_path=MANIFEST, manifest_sha=MANIFEST_SHA):
    require(digest(manifest_path) == manifest_sha, "frozen manifest hash mismatch")
    manifest = json.loads(manifest_path.read_bytes())
    rows = {}
    seen = set()
    for split in SPLITS:
        info = manifest["splits"][split]
        data = (directory / f"{split}.jsonl").read_bytes()
        require(sha256(data).hexdigest() == info["sha256"], f"{split} rows hash mismatch")
        rows[split] = [json.loads(line) for line in data.splitlines()]
        present = 0
        for row in rows[split]:
            image_id, category, count = row["image_id"], row["class"], row["count"]
            require(re.fullmatch(r"[A-Za-z0-9_-]+", image_id) and row["image"] == image_id + ".jpg"
                    and image_id not in seen and row["split"] == split and category in CLASSES
                    and type(count) is int and count >= 0 and row["prompt"] == prompt_for(category)
                    and re.fullmatch(r"[0-9a-f]{64}", row["xml_sha256"]), f"invalid {split} row")
            seen.add(image_id)
            present += int(count > 0)
        require(len(rows[split]) == info["items"] == info["images"] and present == info["present"]
                and len(rows[split]) - present == info["absent"], f"{split} inventory mismatch")
    return rows


def inventory(rows, images, manifest_sha):
    return {"manifest_sha256": manifest_sha, "source_zip_sha256": ZIP_SHA256,
            "source_zip_bytes": ZIP_BYTES, "counts": {split: len(items) for split, items in rows.items()},
            "images": images}


def add_bytes(archive, name, data):
    member = tarfile.TarInfo(name)
    member.size = len(data)
    archive.addfile(member, BytesIO(data))


def build(zip_path, rows, output, manifest_sha=MANIFEST_SHA):
    require(zip_path.stat().st_size == ZIP_BYTES and digest(zip_path) == ZIP_SHA256,
            "DIOR source ZIP size or SHA-256 mismatch")
    output.mkdir()
    images = {}
    with ZipFile(zip_path) as source, tarfile.open(output / PACK_NAME, "w") as archive:
        members = Counter(source.namelist())
        for items in rows.values():
            for row in items:
                name = row["image"]
                jpeg = f"{ROOT}/JPEGImages/{name}"
                annotation = f"{ROOT}/Annotations/{row['image_id']}.xml"
                require(members[jpeg] == members[annotation] == 1, "missing or duplicate ZIP member")
                xml = source.read(annotation)
                require(sha256(xml).hexdigest() == row["xml_sha256"], "frozen annotation hash mismatch")
                filename, counts = parse_voc(xml, row["image_id"], {normalise(category): category for category in CLASSES})
                require(filename == name and counts.get(row["class"], 0) == row["count"],
                        "annotation filename or gold count mismatch")
                data = source.read(jpeg)
                images[name] = sha256(data).hexdigest()
                add_bytes(archive, f"images/{name}", data)
        metadata = json.dumps(inventory(rows, images, manifest_sha), sort_keys=True, indent=2).encode() + b"\n"
        add_bytes(archive, "PACK.json", metadata)
    (output / "PACK.json").write_bytes(metadata)
    listing = "".join(f"{digest(output / name)}  {name}\n" for name in (PACK_NAME, "PACK.json"))
    (output / "SHA256SUMS").write_text(listing)
    print(listing, end="", flush=True)


def verify_pack(archive, directory, rows, pack_sha, manifest_sha=MANIFEST_SHA):
    require(re.fullmatch(r"[0-9a-f]{64}", pack_sha)
            and digest(directory / PACK_NAME) == pack_sha, "private pack tar SHA-256 mismatch")
    metadata = (directory / "PACK.json").read_bytes()
    require(archive.extractfile("PACK.json").read() == metadata, "embedded PACK.json mismatch")
    report = json.loads(metadata)
    names = {row["image"] for items in rows.values() for row in items}
    require(report["images"].keys() == names and report == inventory(rows, report["images"], manifest_sha),
            "pack inventory mismatch")
    members = archive.getmembers()
    require(all(member.isfile() for member in members)
            and Counter(member.name for member in members) == Counter({"PACK.json", *(f"images/{name}" for name in names)}),
            "tar member inventory mismatch")
    for name in names:
        with archive.extractfile(f"images/{name}") as stream:
            require(file_digest(stream, "sha256").hexdigest() == report["images"][name], "JPEG hash mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("zip", "rows", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    build(args.zip, load_rows(args.rows), args.output)


if __name__ == "__main__":
    main()
