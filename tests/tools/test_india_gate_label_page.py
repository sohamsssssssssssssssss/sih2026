import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import urllib.error
import urllib.request

import pytest

from tools.india_gate import label_page as page
from tools.india_gate import sheet

PNG = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
                    "0000000c49444154789c63606060000000040001f61738550000000049454e44ae426082")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_share(root, count=4, without=1):
    """A made-up share and build record: the last `without` rows have no images."""
    ids = [f"IG-test-{n:04d}" for n in range(1, count + 1)]
    share = root / "share" / "sam"
    sheet.create_sheet(share / "sam.csv", "sam", ids)
    record = ["chip_id,status,rgb_sha256,fc_sha256"]
    for n, chip in enumerate(ids):
        if n < count - without:
            for kind in ("rgb", "fc"):
                (share / f"{chip}_{kind}.png").write_bytes(PNG)
            digest = hashlib.sha256(PNG).hexdigest()
            record.append(f"{chip},ok,{digest},{digest}")
        else:
            record.append(f"{chip},excluded,,")
    (root / "record.csv").write_text("\n".join(record) + "\n")
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"chips": [{"chip_id": chip} for chip in ids]}))
    return share, manifest, ids


def loader(root, share, manifest, **options):
    return page.Labels(share, None, manifest, root / "record.csv", **options)


@pytest.fixture
def env(tmp_path):
    share, manifest, ids = make_share(tmp_path)
    load = lambda **options: loader(tmp_path, share, manifest, **options)
    return tmp_path, share, ids, load


def fill(labels, chip, value="0"):
    labels.save(chip, "cloud", "0")
    for name in page.CLASSES:
        for _ in range(("1", "0", "?").index(value) + 1):
            labels.save(chip, "cycle", name)


def test_starts_empty_and_loading_writes_nothing(env):
    root, _, ids, load = env
    labels = load()
    first = labels.rows[ids[0]]
    assert all(first[f] == "" for f in sheet.COLUMNS[2:])
    assert labels.state()["total"] == 3 and labels.state()["done"] == 0
    assert not (root / "v1").exists()


def test_no_image_row_is_excluded_with_reason(env):
    _, _, ids, load = env
    row = load().rows[ids[-1]]
    assert row["cloud_or_nodata"] == "1" and row["note"] == page.NO_IMAGE
    assert not any(row[f] for f in (*sheet.PRESENCE, "dominant_class"))


@pytest.mark.parametrize("damage", ["one", "pair", "empty", "extra"])
def test_share_that_differs_from_the_build_record_refuses(env, damage):
    _, share, ids, load = env
    rgb, fc = share / f"{ids[0]}_rgb.png", share / f"{ids[0]}_fc.png"
    if damage in ("one", "pair"):
        fc.unlink()
    if damage == "pair":
        rgb.unlink()
    if damage == "empty":
        fc.write_bytes(b"")
    if damage == "extra":
        (share / f"{ids[-1]}_rgb.png").write_bytes(PNG)
    with pytest.raises(ValueError, match="Copy the share again"):
        load()


def test_real_manifest_requires_the_pinned_record(tmp_path):
    ids = page.load_chip_ids(page.MANIFEST)
    share = tmp_path / "share" / "sam"
    sheet.create_sheet(share / "sam.csv", "sam", ids)
    (tmp_path / "record.csv").write_text("chip_id,status,rgb_sha256,fc_sha256\n")
    with pytest.raises(ValueError, match="pinned"):
        page.Labels(share, None, page.MANIFEST, tmp_path / "record.csv")


def test_class_cycle_and_dominant_rules(env):
    _, _, ids, load = env
    labels, chip = load(), ids[0]
    seen = [labels.save(chip, "cycle", "water")["row"]["water_present"] for _ in range(4)]
    assert seen == ["1", "0", "?", "1"]
    for bad in ("trees", "?", "nonsense"):
        with pytest.raises(ValueError):
            labels.save(chip, "dominant", bad)
    assert labels.save(chip, "dominant", "water")["row"]["dominant_class"] == "water"
    assert labels.save(chip, "dominant", "water")["row"]["dominant_class"] == ""
    for _ in ("to 0", "to ?"):
        labels.rows[chip]["water_present"] = "1" if _ == "to 0" else "0"
        labels.rows[chip]["dominant_class"] = "water"
        assert labels.save(chip, "cycle", "water")["row"]["dominant_class"] == ""


def test_exclusion_needs_its_own_reason_then_locks_and_unlocks_empty(env):
    _, _, ids, load = env
    labels, chip = load(), ids[0]
    fill(labels, chip, "1")
    labels.save(chip, "dominant", "trees")
    labels.save(chip, "note", "an unrelated note")
    before = dict(labels.rows[chip])
    for op, value in (("cloud", "1"), ("exclude", ""), ("exclude", "   ")):
        with pytest.raises(ValueError):
            labels.save(chip, op, value)
    assert labels.rows[chip] == before
    row = labels.save(chip, "exclude", "thick cloud")["row"]
    assert row["done"] and row["note"] == "thick cloud" and row["cloud_or_nodata"] == "1"
    assert not any(row[f] for f in (*sheet.PRESENCE, "dominant_class"))
    for op in ("cycle", "dominant"):
        with pytest.raises(ValueError, match="(?i)locked"):
            labels.save(chip, op, "trees")
    assert not labels.save(chip, "note", "   ")["row"]["done"]
    row = labels.save(chip, "cloud", "0")["row"]
    assert not row["done"] and all(row[f] == "" for f in sheet.PRESENCE)


@pytest.mark.parametrize("empty", ["cloud_or_nodata", *sheet.PRESENCE])
def test_any_empty_cell_is_unfinished_but_kept(env, empty):
    _, _, ids, load = env
    labels = load()
    fill(labels, ids[0])
    assert page.is_done(labels.rows[ids[0]])  # blank dominant is a legal answer
    assert not page.is_done({**labels.rows[ids[0]], empty: ""})


def test_partial_work_and_awkward_note_survive_reload(env):
    _, _, ids, load = env
    note = 'commas, "quotes"\nand a newline \u092a\u093e\u0928\u0940'
    labels = load()
    labels.save(ids[1], "cycle", "built")
    labels.save(ids[1], "note", note)
    again = load()
    assert again.rows[ids[1]]["built_present"] == "1" and again.rows[ids[1]]["note"] == note


def test_exact_columns_and_blank_unchanged_through_finish(env):
    root, share, ids, load = env
    before = sha(share / "sam.csv")
    labels = load()
    assert labels.finish()["ok"] is False and not labels.final.exists()
    for chip in ids[:3]:
        fill(labels, chip, "?")
    assert labels.finish()["ok"]
    for path in (labels.working, labels.final):
        lines = path.read_text().splitlines()
        assert lines[0] == ("chip_id,labeller,trees_present,shrub_grass_present,cropland_present,"
                            "built_present,water_present,dominant_class,cloud_or_nodata,note")
        assert [line.split(",")[0] for line in lines[1:]] == ids
    assert set(sheet.validate(labels.final, "sam", ids)) == set(ids)
    assert labels.sha.read_text() == f"{sha(labels.final)}  sam.csv\n"
    assert sha(share / "sam.csv") == before
    assert not list((root / "v1").glob("*.tmp"))
    with pytest.raises(ValueError, match="(?i)locked"):
        load().save(ids[0], "cycle", "trees")


def test_finish_never_overwrites_and_recovers_missing_hash(env):
    _, _, ids, load = env
    labels = load()
    for chip in ids[:3]:
        fill(labels, chip)
    labels.final.write_text("something else")
    assert "differs" in labels.finish()["message"]
    assert labels.final.read_text() == "something else" and not labels.sha.exists()
    labels.final.unlink()
    assert labels.finish()["ok"]
    labels.sha.unlink()
    assert labels.locked  # a crash between CSV and hash must not reopen editing
    with pytest.raises(ValueError, match="(?i)locked"):
        labels.save(ids[0], "cycle", "trees")
    assert labels.finish()["ok"] and labels.sha.exists()


def test_finish_blocks_missing_reason(env):
    _, _, ids, load = env
    labels = load()
    for chip in ids[:3]:
        fill(labels, chip)
    labels.save(ids[0], "exclude", "cloud")
    labels.save(ids[0], "note", "")
    assert labels.finish()["chip"] == ids[0] and not labels.final.exists()


def test_failed_replace_keeps_old_file_and_memory(env, monkeypatch):
    _, _, ids, load = env
    labels = load()
    labels.save(ids[0], "cycle", "trees")
    before = labels.working.read_bytes()

    def boom(*args):
        raise OSError("disk full")

    monkeypatch.setattr(page.os, "replace", boom)
    with pytest.raises(OSError):
        labels.save(ids[0], "cycle", "trees")
    assert labels.working.read_bytes() == before and labels.rows[ids[0]]["trees_present"] == "1"
    assert not list(labels.working.parent.glob("*.tmp"))


def test_backup_every_25_holds_settled_values(tmp_path):
    share, manifest, ids = make_share(tmp_path, count=51, without=1)
    labels = loader(tmp_path, share, manifest)
    for chip in ids[:25]:
        fill(labels, chip)
    assert not labels.backups.exists()  # the 25th chip may still be changing
    labels.save(ids[24], "cycle", "water")  # 0 -> ?
    fill(labels, ids[25])
    (first,) = labels.backups.iterdir()
    saved = {row["chip_id"]: row for row in page.read_csv(first)}
    assert saved[ids[24]]["water_present"] == "?" and saved[ids[25]]["cloud_or_nodata"] == ""
    again = loader(tmp_path, share, manifest)  # a restart does not duplicate it
    for chip in ids[26:50]:
        fill(again, chip)
    again.save(ids[0], "note", "x")
    assert len(list(again.backups.iterdir())) == 2
    again.working.unlink()
    with pytest.raises(ValueError, match="backups"):
        loader(tmp_path, share, manifest)


def test_backups_continue_after_restoring_an_older_file(tmp_path):
    share, manifest, ids = make_share(tmp_path, count=51, without=1)
    labels = loader(tmp_path, share, manifest)
    for chip in ids[:30]:
        fill(labels, chip)
    older = labels.working.read_bytes()
    for chip in ids[30:50]:
        fill(labels, chip)
    labels.save(ids[0], "note", "x")
    assert len(list(labels.backups.iterdir())) == 2
    labels.working.write_bytes(older)
    restored = loader(tmp_path, share, manifest)
    for chip in ids[30:50]:
        fill(restored, chip)
    restored.save(ids[0], "note", "y")
    assert len(list(restored.backups.iterdir())) == 3


def test_failed_write_leaves_no_temp_file(env, monkeypatch):
    _, _, ids, load = env
    labels = load()

    def boom(*args):
        raise OSError("disk full")

    monkeypatch.setattr(page.os, "fsync", boom)
    with pytest.raises(OSError):
        labels.save(ids[0], "cycle", "trees")
    assert not list(labels.working.parent.glob("*.tmp"))


def test_second_server_on_the_same_folder_refuses(env):
    _, _, _, load = env
    first = load(lock=True)
    with pytest.raises(ValueError, match="already running"):
        load(lock=True)
    load()  # --check takes no lock
    first.lock_file.close()
    load(lock=True)


def test_blank_final_sheet_is_reported_and_left_alone(env, capsys):
    root, share, ids, _ = env
    final = root / "v1" / "sam.csv"
    sheet.create_sheet(final, "sam", ids)
    before = final.read_bytes()
    page.main([str(share), "--manifest", str(root / "manifest.json"),
               "--build-record", str(root / "record.csv"), "--check"])
    out = capsys.readouterr().out
    assert "LOCKED" in out and "BLANK" in out and final.read_bytes() == before


def test_damaged_working_file_refuses(env):
    _, _, ids, load = env
    labels = load()
    labels.save(ids[0], "cloud", "0")
    labels.working.write_text(",".join(sheet.COLUMNS) + "\n")
    with pytest.raises(ValueError, match="damaged"):
        load()


def test_definitions_are_the_guides_words():
    guide = page.read_guide()
    text = page.GUIDE.read_text(encoding="utf-8")
    source = [line.replace("`", "").replace("**", "") for line in text.splitlines()]
    assert [row[0] for row in guide["table"][1:]] == list(page.CLASSES)
    for row in guide["table"]:
        assert "| " + " | ".join(row) + " |" in source
    for rule in guide["rules"]:
        assert rule in source or "- " + rule in source


@pytest.fixture
def server(env):
    _, _, ids, load = env
    running = page.serve(load(), 0)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{running.server_address[1]}", ids
    running.shutdown()
    running.server_close()


def request(url, body=None, **headers):
    if body is not None:
        headers = {"Content-Type": "application/json", **headers}
        body = json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, body, headers)) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_http_enforces_rules_and_serves_only_listed_images(server):
    base, ids = server
    assert request(base + "/")[0] == 200
    state = json.loads(request(base + "/api/state")[1])
    assert state["guide"] == page.read_guide() and state["total"] == 3
    assert request(f"{base}/img/{ids[0]}/rgb") == (200, PNG)
    assert request(f"{base}/img/{ids[0]}/fc?123") == (200, PNG)  # the page's cache buster
    for path in (f"/img/{ids[-1]}/rgb", "/img/../sam.csv/rgb", "/img/IG-test-9999/fc",
                 "/sam.csv", f"/img/{ids[0]}/sam"):
        assert request(base + path)[0] == 404
    edit = {"chip": ids[0], "op": "dominant", "value": "trees"}
    edit["rev"] = state["rev"]
    assert request(base + "/api/save", edit)[0] == 400
    assert request(base + "/api/save", {**edit, "chip": ids[-1], "op": "cloud", "value": "0"})[0] == 400
    good = {**edit, "op": "cycle"}
    assert request(base + "/api/save", good, Origin="http://evil.example")[0] == 403
    assert request(base + "/api/save", good, **{"Content-Type": "text/plain"})[0] == 403
    assert request(base + "/api/state", Host="evil.example")[0] == 403
    status, body = request(base + "/api/save", good)
    assert status == 200
    # A second tab still holding the old revision can change nothing.
    assert request(base + "/api/save", good)[0] == 409
    assert request(base + "/api/finish", {"rev": state["rev"]})[0] == 409
    assert request(base + "/api/save", {**good, "rev": json.loads(body)["rev"]})[0] == 200


def test_resume_after_kill(env):
    root, share, ids, load = env
    command = [sys.executable, "-u", "-m", "tools.india_gate.label_page", str(share),
               "--manifest", str(root / "manifest.json"), "--build-record", str(root / "record.csv"),
               "--port", "0", "--no-browser"]
    process = subprocess.Popen(command, cwd=page.ROOT, stdout=subprocess.PIPE, text=True)
    try:
        for line in process.stdout:
            if line.startswith("Open "):
                base = line.split()[1].rstrip("/")
                break
        rev = json.loads(request(base + "/api/state")[1])["rev"]

        def send(chip, op, value):
            nonlocal rev
            status, body = request(base + "/api/save", {"chip": chip, "op": op, "value": value, "rev": rev})
            assert status == 200
            rev = json.loads(body)["rev"]

        send(ids[0], "cloud", "0")
        for name in page.CLASSES:
            send(ids[0], "cycle", name)
        send(ids[1], "cycle", "trees")
        assert subprocess.run(command, cwd=page.ROOT, capture_output=True, timeout=30).returncode == 1
    finally:
        os.kill(process.pid, signal.SIGKILL)
        process.wait()
    state = load().state()
    assert [chip["done"] for chip in state["chips"]] == [True, False, False]
    assert state["chips"][1]["trees_present"] == "1" and state["done"] == 1


def test_check_is_read_only(env, capsys):
    root, share, _, _ = env
    before = {path: path.stat().st_mtime_ns for path in root.rglob("*")}
    page.main([str(share), "--manifest", str(root / "manifest.json"),
               "--build-record", str(root / "record.csv"), "--check"])
    assert "4 rows: 3 with an image pair, 1 without" in capsys.readouterr().out
    assert {path: path.stat().st_mtime_ns for path in root.rglob("*")} == before


def test_page_in_a_headless_browser(tmp_path):
    node = shutil.which("node")
    found = [root / "frontend/node_modules/playwright"
             for root in (page.ROOT, Path.home() / "sih2026-integ")
             if (root / "frontend/node_modules/playwright").is_dir()]
    if not node or not found:
        pytest.skip("node with playwright is not installed")
    share, manifest, _ = make_share(tmp_path, count=61, without=1)
    running = page.serve(loader(tmp_path, share, manifest), 0)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    try:
        result = subprocess.run(
            [node, str(Path(__file__).with_name("india_gate_label_page_browser.js")),
             f"http://127.0.0.1:{running.server_address[1]}/"],
            env={**os.environ, "PLAYWRIGHT": str(found[0])}, capture_output=True, text=True, timeout=240)
    finally:
        running.shutdown()
        running.server_close()
    assert result.returncode == 0, result.stdout + result.stderr
