"""Build and export the frozen India land-cover chip cohort after sealing."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import sleep
from urllib.parse import urljoin, urlsplit

import httpx
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

from backend import fresh_scenes as fresh

from . import select, sheet, subset

ROOT = Path(__file__).resolve().parents[2]
GATE = "docs/gates/INDIA-LANDCOVER-GATE.md"
SUBSET = ROOT / "docs/india-gate/aalef-subset.json"
OUT = Path("data/india-gate")
SHARE = Path("labels/india-gate/share")
DATES = ("2026-01-01", "2026-04-30")
SCENE_CLOUD_LIMIT = 10
BAD_LIMIT = 0.10
DISPLAY_MAX = 3000  # 0.30 reflectance in the live reader's units.
SCL_CLEAR = (2, 4, 5, 6)
ARTIFACTS = {"rgb_sha256": "_rgb.png", "fc_sha256": "_fc.png", "npz_sha256": ".npz"}
FIELDS = (
    "chip_id", "region", "lat", "lon", "item_id", "datetime", "scene_cloud",
    "chip_bad_fraction", "status", "reason", *ARTIFACTS,
)


class RejectedItem(ValueError):
    """A permanent scene rejection under the registered quality rules."""


def _git(*args):
    return subprocess.check_output(("git", "-C", str(ROOT), *args))


def _sealed_protocol():
    gate = _git("show", f"HEAD:{GATE}").decode()
    if not re.search(r"(?m)^(?:\*\*)?SEALED\b", gate) or "**DRAFT" in gate:
        raise ValueError("The India land-cover gate must be sealed in the checked-out commit.")
    if (ROOT / GATE).read_text(encoding="utf-8") != gate:
        raise ValueError("The working gate differs from the committed gate.")
    if select.CONFIG.read_bytes() != _git("show", "HEAD:tools/india_gate/regions.yaml"):
        raise ValueError("The working regions differ from the committed regions.")
    # The pinned draft used acquisition time before item ID. Honour the committed wording.
    quality = gate.split("## Date window and quality rule", 1)[1].split("\n## ", 1)[0]
    if not all(value in quality for value in (*DATES, "10%", "0.30")):
        raise ValueError("The sealed acquisition settings need to be reconciled with build.py.")
    time_first = "cloud percentage, UTC acquisition time, item ID" in quality
    if not time_first and "cloud percentage, item ID" not in quality:
        raise ValueError("The sealed scene ordering needs to be reconciled with build.py.")
    hashes = []
    for filename in ("chip-centres.json", SUBSET.name):
        pattern = rf"(?m)^\| \[{re.escape(filename)}\]\([^\n]+?\) \| [^\n]+? \| `([0-9a-f]{{64}})` \|$"
        match = re.search(pattern, gate)
        if not match:
            raise ValueError(f"The sealed gate does not pin the SHA-256 for {filename}.")
        hashes.append(match[1])
    return hashlib.sha256(gate.encode()).hexdigest(), time_first, *hashes


def _historical_ids():
    """Read source IDs from the historical evidence pinned in the gate."""
    folder = "results/landcover-india-promotion/attempt3/g4"
    files = _git("ls-tree", "-r", "--name-only", "2ed45bd", folder).decode().splitlines()
    ids = set()
    for filename in files:
        if filename.endswith(".json") and not filename.endswith("/MANIFEST.json"):
            rows = json.loads(_git("show", f"2ed45bd:{filename}"))["patches"]
            ids.update(row["scenes"]["S2"]["item_id"] for row in rows)
    if len(files) != 17 or not ids:
        raise ValueError("The pinned G4 scene index is incomplete.")
    backups = json.loads((ROOT / "data/fresh-backups/manifest.json").read_text())
    ids.update(row["item_id"] for row in backups if row["sensor"] == "S2")
    ids.add("S2C_43QBB_20250829_0_L2A")  # The separate cloudy-Mumbai fixture.
    return ids


def _retry(operation):
    for attempt in range(3):
        try:
            return operation()
        except httpx.HTTPStatusError as error:
            if error.response.status_code != 429 and error.response.status_code < 500:
                raise
            if attempt == 2:
                raise
        except (httpx.TransportError, OSError):
            if attempt == 2:
                raise
        sleep(2 ** attempt)


def _search(client, point):
    _, endpoint, collection = fresh.PROVIDERS["S2"]
    url = f"{endpoint}/search"
    params = {
        "collections": collection,
        "intersects": json.dumps({"type": "Point", "coordinates": point}),
        "datetime": f"{DATES[0]}T00:00:00Z/{DATES[1]}T23:59:59.999999Z",
        "query": json.dumps({"eo:cloud_cover": {"lt": SCENE_CLOUD_LIMIT}}),
        "limit": 100,
    }
    seen = set()
    while url:
        request_key = (url, json.dumps(params, sort_keys=True))
        if request_key in seen or urlsplit(url).netloc != urlsplit(endpoint).netloc or not url.startswith("https://"):
            raise ValueError("Invalid Earth Search pagination link.")
        seen.add(request_key)

        def page():
            response = client.get(url, params=params)
            response.raise_for_status()
            return response.json()

        result = _retry(page)
        yield from result["features"]
        link = next((link for link in result.get("links", []) if link["rel"] == "next"), None)
        if link and link.get("method", "GET") != "GET":
            raise ValueError("Expected GET pagination from Earth Search.")
        url = urljoin(url, link["href"]) if link else None
        params = None


def _read_scl(asset, grid):
    href = asset["href"]
    if urlsplit(href).scheme != "https":
        raise RejectedItem("invalid SCL asset URL")
    crs, affine = grid
    with rasterio.open("/vsicurl/" + href) as src:
        if src.crs is None:
            raise RejectedItem("SCL asset has no CRS")
        with WarpedVRT(src, crs=crs, transform=affine, width=fresh.CHIP_SIZE,
                       height=fresh.CHIP_SIZE, nodata=0, resampling=Resampling.nearest) as vrt:
            return vrt.read(1)


def _read_item(item, point, bbox):
    assets = item.get("assets", {})
    if not assets.get("scl", {}).get("href"):
        raise RejectedItem("missing SCL asset")
    try:
        offset = fresh._needs_boa_offset(item["properties"])
        bands = [assets[name] for name in fresh.ASSETS["S2"].values()]
        for band in bands:
            metadata = band["raster:bands"][0]
            if not math.isfinite(metadata["scale"]) or metadata["scale"] <= 0:
                raise ValueError("invalid scale")
            if offset and not math.isfinite(metadata["offset"]):
                raise ValueError("invalid offset")
    except (fresh.ProviderError, KeyError, IndexError, TypeError, ValueError) as error:
        raise RejectedItem("missing band or unknown BOA scaling") from error

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_CONNECTTIMEOUT="5",
                      GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MAX_RETRY="0"):
        try:
            reads = [_retry(lambda: fresh._read_band(band, point, "S2", offset)) for band in bands]
        except (KeyError, ValueError) as error:
            raise RejectedItem(f"invalid reflectance asset: {error}") from error
        grid = reads[0][1]
        crs, affine = grid
        if (any(other != grid for _, other in reads) or crs is None or not crs.is_projected
                or crs.linear_units_factor[1] != 1 or (affine.a, affine.b, affine.d, affine.e) != (10, 0, 0, -10)):
            raise RejectedItem("reflectance bands lack a shared native 10 m grid")
        bounds = rasterio.transform.array_bounds(fresh.CHIP_SIZE, fresh.CHIP_SIZE, affine)
        west, south, east, north = transform_bounds(crs, "EPSG:4326", *bounds)
        if not (bbox[0] <= west < east <= bbox[2] and bbox[1] <= south < north <= bbox[3]):
            raise RejectedItem("chip extends outside region bbox")
        pixels = np.stack([array for array, _ in reads])
        if (pixels.shape != (4, fresh.CHIP_SIZE, fresh.CHIP_SIZE)
                or pixels.dtype != np.float32 or not np.isfinite(pixels).all()):
            raise RejectedItem("reflectance window lacks finite float32 pixels")
        scl = _retry(lambda: _read_scl(assets["scl"], grid))
    if scl.shape != pixels.shape[1:]:
        raise RejectedItem("SCL window does not match reflectance grid")
    return pixels, float((~np.isin(scl, SCL_CLEAR)).mean())


def _select_item(items, point, bbox, historical, time_first):
    rejected, candidates = [], []
    for item in items:
        item_id = item["id"]
        try:
            props = item["properties"]
            cloud = float(props["eo:cloud_cover"])
            acquired = datetime.fromisoformat(props["datetime"].replace("Z", "+00:00"))
            if acquired.tzinfo is None or not DATES[0] <= acquired.astimezone(timezone.utc).date().isoformat() <= DATES[1]:
                raise RejectedItem("acquisition outside registered UTC window")
            if not 0 <= cloud < SCENE_CLOUD_LIMIT:
                raise RejectedItem("scene cloud outside registered limit")
            if item_id in historical:
                raise RejectedItem("historical source item")
        except (KeyError, TypeError, ValueError) as error:
            rejected.append({"item_id": item_id, "reason": str(error)})
            continue
        key = (cloud, acquired, item_id) if time_first else (cloud, item_id)
        candidates.append((key, item, cloud))

    for _, item, cloud in sorted(candidates, key=lambda entry: entry[0]):
        bad = None
        try:
            pixels, bad = _read_item(item, point, bbox)
            if bad > BAD_LIMIT:
                raise RejectedItem("chip SCL bad fraction above threshold")
        except RejectedItem as error:
            rejected.append({"item_id": item["id"], "reason": str(error), "chip_bad_fraction": bad})
            continue
        return pixels, {
            "item_id": item["id"], "datetime": item["properties"]["datetime"], "scene_cloud": cloud,
            "chip_bad_fraction": bad, "status": "ok", "reason": json.dumps(rejected) if rejected else "",
        }
    return None, {
        "status": "excluded", "reason": json.dumps({"reason": "no eligible scene", "rejected": rejected}),
    }


def _sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _matches(path, digest):
    return bool(digest and path.is_file() and _sha(path) == digest)


def _write_chip(out_dir, chip_id, pixels, previous):
    with TemporaryDirectory(dir=out_dir) as temporary:
        directory = Path(temporary)
        for field, order in (("rgb_sha256", [2, 1, 0]), ("fc_sha256", [3, 2, 1])):
            preview = np.rint(np.clip(pixels[order] / DISPLAY_MAX, 0, 1) * 255).astype(np.uint8)
            image = Image.fromarray(preview.transpose(1, 2, 0))
            image.resize((480, 480), Image.Resampling.NEAREST).save(directory / (chip_id + ARTIFACTS[field]))
        np.savez_compressed(directory / (chip_id + ARTIFACTS["npz_sha256"]), pixels=pixels)
        hashes = {}
        for field, suffix in ARTIFACTS.items():
            name = chip_id + suffix
            hashes[field] = _sha(directory / name)
        if previous and any(previous[field] != digest for field, digest in hashes.items()):
            raise ValueError(f"{chip_id}: rebuilt files differ from the recorded hashes.")
        for suffix in ARTIFACTS.values():
            name = chip_id + suffix
            (directory / name).replace(out_dir / name)
        return hashes


def _read_rows(out_dir):
    path = out_dir / "build_manifest.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected build manifest columns.")
        return {row["chip_id"]: row for row in reader}


def _write_rows(out_dir, rows):
    with TemporaryDirectory(dir=out_dir) as temporary:
        path = Path(temporary) / "build_manifest.csv"
        with path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows[chip_id] for chip_id in sorted(rows))
        path.replace(out_dir / path.name)


def _frozen_subset(ids):
    assigned = select.load_chip_ids(SUBSET, subset=True)
    seed = select.load_config()["subset_seed"]
    if assigned != subset.sample_subset(ids, seed) or json.loads(SUBSET.read_text())["seed"] != seed:
        raise ValueError("Aalef assignment does not match the registered frozen subset.")
    return assigned


def build(manifest_path, out_dir="data/india-gate", dry_run=False, *, limit=None):
    """Build or resume a single cohort. A limit bounds centres, including completed rows."""
    manifest_path, out_dir = Path(manifest_path), Path(out_dir)
    ids = select.load_chip_ids(manifest_path)
    chips = json.loads(manifest_path.read_text())["chips"]
    regions = select.load_config()["regions"]
    for row in chips:
        west, south, east, north = regions[row["region"]]
        if (not row["chip_id"].startswith(f'IG-{row["region"]}-')
                or not west <= row["lon"] <= east or not south <= row["lat"] <= north):
            raise ValueError(f'{row["chip_id"]}: centre or region mismatch')
    if limit is not None and limit < 0:
        raise ValueError("Limit must be nonnegative.")
    if dry_run:
        for row in chips[:limit]:
            print(f'{row["chip_id"]}: Earth Search S2 L2A at ({row["lat"]}, {row["lon"]}), {DATES[0]} through {DATES[1]} UTC')
        return

    seal, time_first, manifest_sha, subset_sha = _sealed_protocol()
    if not _matches(manifest_path, manifest_sha) or not _matches(SUBSET, subset_sha):
        raise ValueError("Centre or Aalef manifest differs from the SHA-256 in the seal.")
    _frozen_subset(ids)
    identity = {"seal_sha256": seal, "regions_sha256": _sha(select.CONFIG),
                "manifest_sha256": manifest_sha, "subset_sha256": subset_sha, "chip_ids": sorted(ids)}
    out_dir.mkdir(parents=True, exist_ok=True)
    state = out_dir / "build_identity.json"
    if state.exists():
        if json.loads(state.read_text()) != identity:
            raise ValueError("Build inputs differ from the original frozen cohort.")
    else:
        select.write_json(state, identity)
    rows = _read_rows(out_dir)
    historical = _historical_ids()
    with httpx.Client(timeout=30) as client:
        for row in chips[:limit]:
            chip_id = row["chip_id"]
            previous = rows.get(chip_id)
            if previous and (previous["status"] == "excluded" or all(
                _matches(out_dir / (chip_id + suffix), previous[field]) for field, suffix in ARTIFACTS.items()
            )):
                continue
            point = row["lon"], row["lat"]
            pixels, result = _select_item(_search(client, point), point, regions[row["region"]],
                                          historical, time_first)
            if previous and (pixels is None or result["item_id"] != previous["item_id"]):
                raise ValueError(f"{chip_id}: rebuild would change the selected source item.")
            if pixels is not None:
                result.update(_write_chip(out_dir, chip_id, pixels, previous))
            rows[chip_id] = {**row, **result}
            _write_rows(out_dir, rows)


def export_for_labeller(labeller, out_dir, *, manifest=None, subset_path=None):
    """Copy only assigned, verified PNGs and a blank sheet into a new share.

    ``manifest`` and ``subset_path`` (given together) narrow the frozen cohort, never reselect it.
    """
    if labeller not in sheet.LABELLERS:
        raise ValueError(f"Unknown labeller {labeller!r}")
    out_dir = Path(out_dir)
    identity = json.loads((out_dir / "build_identity.json").read_text())
    rows = _read_rows(out_dir)
    if not _matches(SUBSET, identity["subset_sha256"]):
        raise ValueError("Aalef assignment differs from the frozen subset.")
    ids = identity["chip_ids"]
    if set(ids) != rows.keys():
        raise ValueError("Complete the frozen cohort before exporting shares.")
    assigned = _frozen_subset(ids)
    if manifest is not None or subset_path is not None:
        if manifest is None or subset_path is None:
            raise ValueError("Give both a narrowed manifest and its subset.")
        kept = set(select.load_chip_ids(manifest))
        assigned = [chip for chip in assigned if chip in kept]
        if not kept <= set(ids) or select.load_chip_ids(subset_path, subset=True) != assigned:
            raise ValueError("Narrowed files must only remove IDs from the frozen cohort and subset.")
        ids = [chip for chip in ids if chip in kept]
    ids = assigned if labeller == "aalef" else ids
    destination = SHARE / labeller
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        share = Path(temporary) / labeller
        share.mkdir()
        for chip_id in ids:
            if not select.CHIP_ID.fullmatch(chip_id):
                raise ValueError(f"Invalid chip ID: {chip_id}")
            if rows[chip_id]["status"] != "ok":
                continue
            for field in ("rgb_sha256", "fc_sha256"):
                source = out_dir / (chip_id + ARTIFACTS[field])
                if not _matches(source, rows[chip_id][field]):
                    raise ValueError(f"Missing or changed preview: {source}")
                shutil.copyfile(source, share / source.name)
        # The gate retains unavailable IDs in the labelling sheets as excluded rows.
        sheet.create_sheet(share / f"{labeller}.csv", labeller, ids)
        share.rename(destination)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    build(args.manifest, args.out_dir, args.dry_run, limit=args.limit)


if __name__ == "__main__":
    main()
