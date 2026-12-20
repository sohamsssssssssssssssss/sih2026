"""Offline tests for the India gate chip builder."""

import csv
from datetime import date
import json

import httpx
import numpy as np
from PIL import Image
import pytest
from rasterio.crs import CRS
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from tools.india_gate import build, select, sheet, subset


POINT = (77.56, 12.95)
BBOX = (77.40, 12.80, 77.75, 13.10)
CRS_43 = CRS.from_epsg(32643)
GRID = (CRS_43, from_origin(777100, 1433000, 10, 10))
SIZE = 120
CHECK_SEAL = build._sealed_protocol
HTTP_SEND = httpx.Client.send


def item(item_id, cloud, acquired="2026-02-01T09:30:00Z", applied=True):
    return {
        "id": item_id,
        "properties": {"datetime": acquired, "eo:cloud_cover": cloud,
                       "earthsearch:boa_offset_applied": applied, "s2:processing_baseline": "05.11"},
        "assets": {
            band: {"href": f"https://example.invalid/{item_id}/{band}.tif",
                   "raster:bands": [{"scale": 0.0001, "offset": -0.1}]}
            for band in (*build.fresh.ASSETS["S2"].values(), "scl")
        },
    }


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected network or remote raster access")

    monkeypatch.setattr(httpx.Client, "send", forbidden)
    monkeypatch.setattr(build.rasterio, "open", forbidden)


@pytest.fixture
def mock_bands(monkeypatch):
    reads = []
    values = dict(blue=-500, green=1500, red=4500, nir=750)

    def read_band(asset, point, sensor, offset):
        filename = asset["href"].split("/")[-1]
        reads.append(filename)
        return np.full((SIZE, SIZE), values[filename.removesuffix(".tif")], np.float32), GRID

    monkeypatch.setattr(build.fresh, "_read_band", read_band)
    monkeypatch.setattr(build, "_read_scl", lambda *_: np.full((SIZE, SIZE), 4, np.uint8))
    return reads


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    out_dir = tmp_path / "chips"
    manifest = out_dir / "manifest.json"
    chips = [
        {"chip_id": f"IG-bengaluru-{number:04d}", "region": "bengaluru", "lon": POINT[0], "lat": POINT[1]}
        for number in range(1, 5)
    ]
    ids = [row["chip_id"] for row in chips]
    assigned = subset.sample_subset(ids, 26168)
    select.write_json(manifest, {"chips": chips})
    subset_path = out_dir / "aalef-subset.json"
    select.write_json(subset_path, {"seed": 26168, "chip_ids": assigned})
    monkeypatch.setattr(build, "SUBSET", subset_path)
    seal = ("test-seal", False, build._sha(manifest), build._sha(subset_path))
    monkeypatch.setattr(build, "_sealed_protocol", lambda: seal)
    monkeypatch.setattr(build, "_historical_ids", lambda: set())
    return manifest, out_dir, ids, assigned


def test_search_window_pagination_and_retry(monkeypatch):
    requests, delays = [], []
    first = item("z", 1)
    second = item("a", 1)

    def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(429)
        if len(requests) == 2:
            return httpx.Response(200, json={"features": [first], "links": [
                {"rel": "next", "href": "?next=page2"},
            ]})
        return httpx.Response(200, json={"features": [second]})

    monkeypatch.setattr(httpx.Client, "send", HTTP_SEND)
    monkeypatch.setattr(build, "sleep", delays.append)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert list(build._search(client, POINT)) == [first, second]
    assert delays == [1]
    assert requests[0].url.params["collections"] == "sentinel-2-l2a"
    assert requests[0].url.params["datetime"] == "2026-01-01T00:00:00Z/2026-04-30T23:59:59.999999Z"
    assert json.loads(requests[0].url.params["intersects"])["coordinates"] == list(POINT)
    assert requests[-1].url.params["next"] == "page2"


@pytest.mark.parametrize(("time_first", "expected"), [(False, "a"), (True, "z")])
def test_scene_selection_cloud_and_tie_break(mock_bands, time_first, expected):
    items = [item("b", 5), item("z", 2), item("a", 2, "2026-03-01T09:00:00Z"),
             item("old", 0), item("too-cloudy", 10), item("outside", 0, "2025-12-31T09:00:00Z")]
    _, result = build._select_item(items, POINT, BBOX, {"old"}, time_first)
    assert result["item_id"] == expected
    assert result["scene_cloud"] == 2
    assert {row["item_id"] for row in json.loads(result["reason"])} == {"old", "too-cloudy", "outside"}
    assert len(mock_bands) == 4


def test_chip_qa_rejects_then_accepts_at_threshold(monkeypatch, mock_bands):
    def scl(asset, grid):
        qa = np.full((SIZE, SIZE), 4, np.uint8)
        if "/a/" in asset["href"]:
            qa[:13] = 3
        else:
            qa[:12] = np.array([0, 1, 3, 7, 8, 9, 10, 11] * 15)
        return qa

    monkeypatch.setattr(build, "_read_scl", scl)
    best = item("missing-scl", 0)
    del best["assets"]["scl"]
    _, result = build._select_item([item("b", 2), item("a", 1), best], POINT, BBOX, set(), False)
    assert result["item_id"] == "b"
    assert result["chip_bad_fraction"] == 0.10
    rejected = json.loads(result["reason"])
    assert [(row["item_id"], row["reason"]) for row in rejected] == [
        ("missing-scl", "missing SCL asset"), ("a", "chip SCL bad fraction above threshold")]
    assert rejected[1]["chip_bad_fraction"] == pytest.approx(13 / 120)


def test_scl_nearest_neighbour_on_reflectance_grid(monkeypatch):
    _, affine = GRID
    source_affine = from_origin(affine.c, affine.f, 20, 20)
    qa = np.full((60, 60), 4, np.uint8)
    qa[0, 0] = 9
    with MemoryFile() as buffer:
        with buffer.open(driver="GTiff", width=60, height=60, count=1, dtype="uint8",
                         crs=CRS_43, transform=source_affine) as dest:
            dest.write(qa, 1)
        monkeypatch.setattr(build.rasterio, "open", lambda *_: buffer.open())
        result = build._read_scl({"href": "https://example.invalid/qa.tif"}, GRID)
    np.testing.assert_array_equal(result, qa.repeat(2, axis=0).repeat(2, axis=1))


def test_preview_size_band_order_and_clipping(cohort, mock_bands, monkeypatch):
    manifest, out_dir, ids, _ = cohort
    monkeypatch.setattr(build, "_search", lambda *_: [item("clear", 1)])
    build.build(manifest, out_dir, limit=1)
    chip = ids[0]
    for suffix, expected in (("rgb", (255, 128, 0)), ("fc", (64, 255, 128))):
        with Image.open(out_dir / f"{chip}_{suffix}.png") as image:
            assert image.size == (480, 480)
            assert image.mode == "RGB"
            assert image.getpixel((0, 0)) == expected
    with np.load(out_dir / f"{chip}.npz") as archive:
        assert archive["pixels"].dtype == np.float32
        assert archive["pixels"].shape == (4, SIZE, SIZE)
        np.testing.assert_array_equal(archive["pixels"][:, 0, 0], [-500, 1500, 4500, 750])
    row = build._read_rows(out_dir)[chip]
    for field, suffix in build.ARTIFACTS.items():
        assert row[field] == build._sha(out_dir / (chip + suffix))


@pytest.mark.parametrize(("applied", "expected"), [(True, 3000), (False, 2000)])
def test_scaling_matches_live_fetch_on_same_mocked_raw_pixels(monkeypatch, applied, expected):
    scene = item("scale", 1, applied=applied)
    x, y = (values[0] for values in build.fresh.transform("EPSG:4326", CRS_43, [POINT[0]], [POINT[1]]))
    affine = from_origin(x - 640, y + 640, 10, 10)
    raw = np.full((128, 128), 3000, dtype=np.uint16)
    with MemoryFile() as buffer:
        with buffer.open(driver="GTiff", width=128, height=128, count=1, dtype="uint16",
                         crs=CRS_43, transform=affine) as dest:
            dest.write(raw, 1)
        monkeypatch.setattr(build.rasterio, "open", lambda _: buffer.open())
        monkeypatch.setattr(build, "_read_scl", lambda *_: np.full((SIZE, SIZE), 4, np.uint8))
        monkeypatch.setattr(build.fresh, "_item_for", lambda *_: scene)
        request = build.fresh.FreshRequest(lat=POINT[1], lon=POINT[0], start_date=date(2026, 2, 1))
        chip, _ = build._read_item(scene, POINT, BBOX)
        with MemoryFile(build.fresh.fetch_chip(None, request, POINT)) as live, live.open() as raster:
            np.testing.assert_array_equal(chip, raster.read())
    np.testing.assert_allclose(chip, expected, atol=0.001, rtol=0)


def test_resume_checks_hashes_and_preserves_excluded_ids(cohort, mock_bands, monkeypatch):
    manifest, out_dir, ids, _ = cohort
    searches = []

    def search(client, point):
        searches.append(point)
        return [item("clear", 1)] if len(searches) in {1, 3} else []

    monkeypatch.setattr(build, "_search", search)
    build.build(manifest, out_dir, limit=2)
    build.build(manifest, out_dir, limit=2)
    assert len(searches) == 2
    assert build._read_rows(out_dir)[ids[1]]["status"] == "excluded"
    (out_dir / f"{ids[0]}_rgb.png").write_bytes(b"damaged")
    build.build(manifest, out_dir, limit=2)
    assert len(searches) == 3
    assert build._matches(out_dir / f"{ids[0]}_rgb.png", build._read_rows(out_dir)[ids[0]]["rgb_sha256"])


def test_export_aalef_only_assigned_pngs_and_blank_csv(cohort, mock_bands, monkeypatch, tmp_path):
    manifest, out_dir, _, assigned = cohort
    monkeypatch.setattr(build, "_search", lambda *_: [item("clear", 1)])
    monkeypatch.setattr(build, "SHARE", tmp_path / "labels" / "india-gate" / "share")
    build.build(manifest, out_dir)
    (out_dir / "sam.csv").write_text("private")
    (out_dir / "predictions.json").write_text("private")
    destination = build.export_for_labeller("aalef", out_dir)
    assert {file.name for file in destination.iterdir()} == {
        "aalef.csv", *(chip + suffix for chip in assigned for suffix in ("_rgb.png", "_fc.png")),
    }
    with (destination / "aalef.csv").open(newline="") as source:
        reader = csv.DictReader(source)
        assert tuple(reader.fieldnames) == sheet.COLUMNS
        assert list(reader) == [dict.fromkeys(sheet.COLUMNS, "") | {"chip_id": chip, "labeller": "aalef"}
                                for chip in assigned]


def test_export_narrowed_cohort_drops_ids_without_reselecting(cohort, mock_bands, monkeypatch, tmp_path):
    manifest, out_dir, ids, assigned = cohort
    monkeypatch.setattr(build, "_search", lambda *_: [item("clear", 1)])
    monkeypatch.setattr(build, "SHARE", tmp_path / "share")
    build.build(manifest, out_dir)
    dropped = assigned[0]
    kept = [chip for chip in ids if chip != dropped]
    narrow, narrow_subset = tmp_path / "v2.json", tmp_path / "v2-subset.json"
    select.write_json(narrow, {"chips": [{"chip_id": chip} for chip in kept]})
    select.write_json(narrow_subset, {"chip_ids": [kept[0]] if assigned[1:] != [kept[0]] else [kept[1]]})
    with pytest.raises(ValueError, match="only remove IDs"):
        build.export_for_labeller("sam", out_dir, manifest=narrow, subset_path=narrow_subset)
    with pytest.raises(ValueError, match="both"):
        build.export_for_labeller("sam", out_dir, manifest=narrow)
    narrow_subset.unlink()
    select.write_json(narrow_subset, {"chip_ids": assigned[1:]})
    destination = build.export_for_labeller("sam", out_dir, manifest=narrow, subset_path=narrow_subset)
    assert {file.name for file in destination.iterdir()} == {
        "sam.csv", *(chip + suffix for chip in kept for suffix in ("_rgb.png", "_fc.png")),
    }


def test_dry_run_never_constructs_client_or_writes(cohort, monkeypatch, capsys):
    manifest, out_dir, ids, _ = cohort
    monkeypatch.setattr(build.httpx, "Client", lambda **_: pytest.fail("dry run opened a client"))
    build.main(["--manifest", str(manifest), "--out-dir", str(out_dir), "--limit", "1", "--dry-run"])
    output = capsys.readouterr().out
    assert ids[0] in output and ids[1] not in output
    assert not (out_dir / "build_manifest.csv").exists()
    assert not (out_dir / "build_identity.json").exists()


def test_draft_cannot_build(cohort, monkeypatch):
    manifest, out_dir, _, _ = cohort
    monkeypatch.setattr(build, "_sealed_protocol", CHECK_SEAL)
    monkeypatch.setattr(build, "_git", lambda *_: b"**DRAFT -- not sealed**")
    monkeypatch.setattr(build.httpx, "Client", lambda **_: pytest.fail("draft opened a client"))
    with pytest.raises(ValueError, match="must be sealed"):
        build.build(manifest, out_dir)



def test_build_rejects_manifest_with_wrong_sealed_hash(cohort, monkeypatch):
    manifest, out_dir, _, _ = cohort
    manifest.write_text(manifest.read_text() + "\n")
    monkeypatch.setattr(build.httpx, "Client", lambda **_: pytest.fail("bad manifest opened a client"))
    with pytest.raises(ValueError, match="differs from the SHA-256"):
        build.build(manifest, out_dir)


def test_resume_will_not_replace_published_source(cohort, mock_bands, monkeypatch):
    manifest, out_dir, ids, _ = cohort
    monkeypatch.setattr(build, "_search", lambda *_: [item("original", 1)])
    build.build(manifest, out_dir, limit=1)
    damaged = out_dir / f"{ids[0]}_rgb.png"
    damaged.write_bytes(b"damaged")
    monkeypatch.setattr(build, "_search", lambda *_: [item("newly-indexed", 0)])
    with pytest.raises(ValueError, match="change the selected source item"):
        build.build(manifest, out_dir, limit=1)
    assert damaged.read_bytes() == b"damaged"
    assert build._read_rows(out_dir)[ids[0]]["item_id"] == "original"
