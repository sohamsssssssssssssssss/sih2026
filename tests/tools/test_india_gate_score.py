"""India gate scoring on made-up labels, chips, model outputs and maps. Never the real cohort."""

import csv
import json
import shutil

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import transform

from backend import fresh_scenes as fresh
from tools.india_gate import adjudicate as adj
from tools.india_gate import agree, label_page, score, sheet

IDS = adj.load_chip_ids(adj.CENTRES)
ASSIGNED = set(adj.load_chip_ids(adj.SUBSET, subset=True))
REGION = {chip: chip.split("-")[1] for chip in IDS}
REGIONS = sorted(set(REGION.values()))
OK_PER_REGION = dict(zip(REGIONS, (33, 34, 37, 35, 37, 39, 38)))
OK = [chip for region in REGIONS for chip in [c for c in IDS if REGION[c] == region][:OK_PER_REGION[region]]]
CLASSES = score.CLASSES


@pytest.fixture(autouse=True)
def nothing_real(tmp_path, monkeypatch):
    monkeypatch.setattr(adj, "REAL_ROOT", tmp_path / "real")
    monkeypatch.setattr(adj, "REAL_ATTEMPT", tmp_path / "real-attempt.json")
    monkeypatch.setattr(adj, "REAL_RESULTS", tmp_path / "real-results")
    monkeypatch.setattr(score, "check_code", lambda: {"scorer_commit": "made-up"})


def truth(chip, name):
    """Made-up labels: every class present on a third of the chips, in every region."""
    return str(int((int(chip[-4:]) + CLASSES.index(name)) % 3 == 0))


def made_up(labeller, edit=None):
    rows = {}
    for chip in adj.assigned_ids(labeller):
        row = dict.fromkeys(sheet.COLUMNS, "")
        row.update(chip_id=chip, labeller=labeller, cloud_or_nodata="0")
        if chip not in OK:
            row.update(cloud_or_nodata="1", note=label_page.NO_IMAGE)
        else:
            row.update({f"{name}_present": truth(chip, name) for name in CLASSES})
        if edit:
            edit(row)
        rows[chip] = row
    return rows


def put(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=sheet.COLUMNS)
        writer.writeheader()
        writer.writerows(rows.values())


def get(path):
    with path.open(newline="", encoding="utf-8") as source:
        return {row["chip_id"]: row for row in csv.DictReader(source)}


def cohort(tmp_path, sam_edit=None, aalef_edit=None, lock=True, name="cohort"):
    root = tmp_path / name
    data = root / "data/india-gate"
    data.mkdir(parents=True)
    np.savez_compressed(data / "one.npz", pixels=np.zeros((4, 120, 120), np.float32))
    lines = ["chip_id,region,lat,lon,item_id,datetime,status,reason,npz_sha256"]
    for chip in IDS:
        if chip in OK:
            shutil.copyfile(data / "one.npz", data / f"{chip}.npz")
            lines.append(f"{chip},{REGION[chip]},13,77.5,S2A_43PGQ_{chip},2026-02-01,ok,,{adj.sha(data / 'one.npz')}")
        else:
            lines.append(f"{chip},{REGION[chip]},13,77.5,,,excluded,,")
    (data / "build_manifest.csv").write_text("\n".join(lines) + "\n")
    gate = adj.Gate(root=root, attempt=tmp_path / f"{name}-attempt.json", results=tmp_path / f"{name}-results",
                    record_sha=adj.sha(data / "build_manifest.csv"), ok_chips=len(OK))
    sam, aalef = made_up("sam", sam_edit), made_up("aalef", aalef_edit)
    put(gate.v1 / "sam.csv", sam)
    (gate.v1 / "sam.csv.sha256").write_text(f"{adj.sha(gate.v1 / 'sam.csv')}  sam.csv\n")
    put(gate.v1 / "aalef.csv", aalef)
    if lock:
        adj.lock(gate)
    return gate


def model(kind="good", calls=None):
    def predict(pixels, row, npz_sha):
        chip = row["chip_id"]
        if calls is not None:
            calls.append(chip)
        if chip == "probe" or kind == "constant":
            return dict.fromkeys(CLASSES, 0.5)
        sign = 1 if kind == "good" else -1
        return {name: 0.5 + sign * (0.4 if truth(chip, name) == "1" else -0.4) for name in CLASSES}
    return predict


def no_map(row):
    return {"full": True, "counts": {name: 14400 * int(truth(row["chip_id"], name)) for name in CLASSES}}


def run(gate, go=True, predictor=None):
    return score.run(gate, go=go, predictor=predictor or model(), worldcover=no_map)


# Verdicts


def test_pass_report_and_single_attempt(tmp_path):
    gate = cohort(tmp_path)
    calls = []
    assert run(gate, go=False, predictor=model(calls=calls))["ready"]
    assert calls == ["probe"] and not gate.attempt.exists() and not any(gate.results.iterdir())
    calls.clear()
    report = run(gate, predictor=model(calls=calls))
    assert report["verdict"] == "PASS" and report["metrics"]["map"] == 1.0
    assert sorted(calls) == sorted([*OK, "probe"])  # once per included chip
    assert report["metrics"]["defined_draws"] == 2000 and report["eligible_chips"] == 253
    assert report["worldcover"]["per_class"]["water"]["kappa"] == 1.0
    assert report["flow_by_region"]["bengaluru"] == {"centres": 40, "included": 33, "no_image": 7}
    published = (gate.results / "report.json").read_text()
    assert json.loads(published)["verdict"] == "PASS" and "trees_present" not in published
    with pytest.raises(ValueError, match="Already scored"):
        run(gate)
    shutil.rmtree(gate.results)
    shutil.rmtree(gate.labels / "score")
    with pytest.raises(ValueError, match="Already scored"):  # the attempt record alone still blocks
        run(gate)


@pytest.mark.parametrize("kind", ["constant", "inverted"])
def test_fail(tmp_path, kind):
    report = run(cohort(tmp_path), predictor=model(kind))
    assert report["verdict"] == "FAIL"
    if kind == "constant":  # equal to the class-frequency prior: the lower bound is exactly 0
        assert report["metrics"]["delta_ci95"] == [0.0, 0.0] and report["metrics"]["delta"] == 0.0


def test_inconclusive_when_too_few_draws_are_defined(tmp_path):
    home = max(REGIONS, key=lambda region: sum(
        chip in ASSIGNED and int(chip[-4:]) % 2 == 0 for chip in OK if REGION[chip] == region))
    def water_in_one_region(row):
        if row["cloud_or_nodata"] == "0":
            row["water_present"] = str(int(REGION[row["chip_id"]] == home and int(row["chip_id"][-4:]) % 2 == 0))
    report = run(cohort(tmp_path, water_in_one_region, water_in_one_region))
    assert report["verdict"] == "INCONCLUSIVE" and report["model_run"]
    assert 0 < report["metrics"]["defined_draws"] < 1900


def flag(chips):
    def edit(row):
        if row["chip_id"] in chips:
            row.update(dict.fromkeys((*sheet.PRESENCE, "dominant_class"), ""), cloud_or_nodata="1", note="cloud")
    return edit


def stopped(gate, expected):
    calls = []
    dry = run(gate, go=False, predictor=model(calls=calls))
    assert not dry["ready"] and any(expected in reason for reason in dry["reasons"])
    assert expected in dry["message"] and "use the single attempt" in dry["message"]
    assert not calls and not gate.attempt.exists()
    report = run(gate, predictor=model(calls=calls))
    assert report["verdict"] == "INCONCLUSIVE" and not report["model_run"] and not calls
    assert any(expected in reason for reason in report["reasons"]), report["reasons"]
    assert gate.attempt.exists()
    return report


@pytest.mark.parametrize("who", ["sam", "aalef"])
def test_region_floor_30_passes_and_29_is_inconclusive(tmp_path, who):
    mine = [chip for chip in OK if REGION[chip] == "bengaluru" and (who == "sam" or chip in ASSIGNED)]
    theirs = [chip for chip in OK if REGION[chip] == "bengaluru" and chip not in mine]
    for name, removed in (("thirty", 3), ("twentynine", 4)):
        chips = set((mine + theirs)[:removed])
        assert who != "aalef" or set(list(chips)) & ASSIGNED
        edits = {f"{who}_edit": flag(chips)}
        if who == "aalef":  # an exclusion by either rater removes the chip
            edits["sam_edit"] = flag(chips - ASSIGNED)
        gate = cohort(tmp_path, name=name, **edits)
        if removed == 3:
            assert run(gate)["verdict"] == "PASS"
        else:
            stopped(gate, "coverage): bengaluru has 29")


def test_class_support_10_scores_and_9_stops_the_whole_gate(tmp_path):
    # Keeps >= 5 paired positives per rater while pooled positives are exactly 10 or 9.
    paired = [chip for chip in OK if chip in ASSIGNED][:6]
    rest = [chip for chip in OK if chip not in ASSIGNED]
    for name, total in (("ten", 10), ("nine", 9)):
        positives = set(paired + rest[::20][: total - 6])
        assert len(positives) == total
        def water(row):
            if row["cloud_or_nodata"] == "0":
                row["water_present"] = str(int(row["chip_id"] in positives))
        gate = cohort(tmp_path, water, water, name=name)
        if total == 10:
            report = run(gate)
            assert report["metrics"]["per_class"]["water"]["positive"] == 10
        else:
            stopped(gate, "class support): water has 9 positives")


def test_unreliable_labelling_stops_before_scoring(tmp_path):
    four = set([chip for chip in OK if chip in ASSIGNED][:4])
    def water(row):
        if row["cloud_or_nodata"] == "0":
            row["water_present"] = str(int(row["chip_id"] in four))
    report = stopped(cohort(tmp_path, aalef_edit=water), "labelling reliability): water")
    assert report["original_agreement"]["per_class"]["water"]["aalef_positive"] == 4


@pytest.mark.parametrize(("draws", "lower", "expected"), [
    (1900, 1e-12, "PASS"), (1900, 0.0, "FAIL"), (1900, -0.1, "FAIL"), (2000, 0.01, "PASS"),
    (1899, 0.5, "INCONCLUSIVE"), (0, 0.0, "INCONCLUSIVE"),
])
def test_verdict_thresholds(draws, lower, expected):
    assert score.verdict(draws, lower) == expected


def pairs(a, b, c, d):
    """Sheets with a yes/yes, b yes/no, c no/yes and d no/no trees pairs."""
    calls = ["11"] * a + ["10"] * b + ["01"] * c + ["00"] * d
    blank = lambda value: {"cloud_or_nodata": "0", "dominant_class": "",
                           **{f"{name}_present": value for name in CLASSES}}
    ids = [f"IG-x-{n:04d}" for n in range(len(calls))]
    return ({i: blank(v[0]) for i, v in zip(ids, calls)}, {i: blank(v[1]) for i, v in zip(ids, calls)})


@pytest.mark.parametrize(("table", "status"), [
    ((4, 1, 1, 4), "sufficient"),              # kappa exactly 0.60 does not trigger
    ((20, 5, 5, 20), "sufficient"),            # exactly 0.60 again, other n
    ((12, 3, 3, 11), "adjudicate"),            # just below
    ((5, 0, 0, 5), "sufficient"),              # five positives and five negatives each
    ((4, 0, 0, 6), "insufficient_support"),
    ((6, 0, 0, 4), "insufficient_support"),
    ((4, 0, 1, 5), "insufficient_support"),    # one rater short is enough
])
def test_agreement_thresholds(table, status):
    assert agree.agreement(*pairs(*table))["per_class"]["trees"]["status"] == status


# Adjudication and the hard stop


DISPUTED = [chip for chip in OK if chip in ASSIGNED and truth(chip, "trees") == "1"][:10] + [
    chip for chip in OK if chip in ASSIGNED and truth(chip, "trees") == "0"][:10]
UNSURE = next(chip for chip in OK if chip in ASSIGNED and chip not in DISPUTED)


def disputing(row):
    if row["chip_id"] in DISPUTED:
        row["trees_present"] = str(1 - int(truth(row["chip_id"], "trees")))
    if row["chip_id"] == UNSURE:
        row["trees_present"] = "?"


def disputed_gate(tmp_path):
    def dominant(row):
        if row["cloud_or_nodata"] == "0" and row["trees_present"] == "1":
            row["dominant_class"] = "trees"
    return cohort(tmp_path, dominant, disputing)


def fill(gate, label=lambda chip, name: truth(chip, name), confirm="yes"):
    for name, column, value in (
            ("adjudication.csv", "final_label", lambda row: label(row["chip_id"], row["class"])),
            ("clarifications.csv", "clarification", lambda row: "made-up rule")):
        columns = adj.DISAGREEMENT_COLUMNS if name[0] == "a" else adj.CLARIFICATION_COLUMNS
        rows = adj.read_table(gate.v2 / name, columns)
        for row in rows:
            row[column] = value(row)
            if "applied_to_all_usable_chips" in row:
                row["applied_to_all_usable_chips"] = confirm
        (gate.v2 / name).unlink()
        adj.table(gate.v2 / name, columns, rows)


def test_adjudication_sheet_lists_only_disagreements_with_no_hint(tmp_path):
    gate = disputed_gate(tmp_path)
    rows = adj.read_table(adj.write_adjudication_sheet(gate), adj.DISAGREEMENT_COLUMNS)
    assert rows == [{"chip_id": chip, "class": "trees", "final_label": ""} for chip in sorted(DISPUTED)]
    assert UNSURE not in DISPUTED  # a ? pair is not a disagreement


def test_adjudication_must_be_complete_before_any_score(tmp_path):
    gate = disputed_gate(tmp_path)
    def refused(match):
        with pytest.raises(ValueError, match=match):
            run(gate)
        assert not gate.attempt.exists()
    refused("not locked")
    adj.write_adjudication_sheet(gate)
    with pytest.raises(ValueError, match="1 or 0"):
        adj.apply_agreed(gate)
    fill(gate, confirm="")
    adj.apply_agreed(gate)
    with pytest.raises(ValueError, match="not confirmed"):
        adj.lock_final(gate)
    refused("not locked")
    fill(gate)
    adj.lock_final(gate)
    for name in adj.FINAL_FILES:
        path = gate.v2 / name
        before = path.read_bytes()
        path.write_bytes(before + b"\n")
        refused("changed after it was locked")
        path.write_bytes(before)
    report = run(gate)
    assert report["verdict"] == "PASS" and report["adjudication"]["reviewed_pairs"] == {"trees": 20}
    assert report["adjudication"]["sam_presence_labels_changed"]["trees"] == 0
    assert "v2_sam.csv" in report["hashes"]


def test_apply_clears_dominant_and_v2_changes_are_limited(tmp_path):
    gate = disputed_gate(tmp_path)
    adj.write_adjudication_sheet(gate)
    chip = next(c for c in DISPUTED if truth(c, "trees") == "1")
    fill(gate, label=lambda c, name: "0" if c == chip else truth(c, name))
    adj.apply_agreed(gate)
    assert get(gate.v2 / "sam.csv")[chip]["dominant_class"] == ""
    assert get(gate.v2 / "aalef.csv")[chip]["trees_present"] == "0"
    good = {name: get(gate.v2 / name) for name in ("sam.csv", "aalef.csv")}
    other = next(c for c in OK if c not in DISPUTED and c in ASSIGNED and truth(c, "trees") == "0")
    for name, where, change, error in (
            ("sam.csv", other, {"water_present": "?"}, "may not change"),
            ("sam.csv", chip, {"trees_present": "1"}, "agreed call"),
            ("aalef.csv", other, {"trees_present": "1"}, "may not change"),
            ("sam.csv", other, {"note": "x"}, "fixed"),
            ("sam.csv", other, {"trees_present": "1", "dominant_class": "trees"}, "dominant_class is kept"),
            ("sam.csv", other, flag({other}), "fixed")):
        rows = {c: dict(row) for c, row in good[name].items()}
        change(rows[where]) if callable(change) else rows[where].update(change)
        put(gate.v2 / name, rows)
        with pytest.raises(ValueError, match=error):
            adj.lock_final(gate)
        put(gate.v2 / name, good[name])
    rows = {c: dict(row) for c, row in good["sam.csv"].items()}
    rows[other]["trees_present"] = "1"  # Sam re-applying the clarification to another chip
    put(gate.v2 / "sam.csv", rows)
    adj.lock_final(gate)
    assert run(gate)["adjudication"]["sam_presence_labels_changed"]["trees"] == 2


def test_no_adjudication_refuses_stray_v2_files(tmp_path):
    gate = cohort(tmp_path)
    with pytest.raises(ValueError, match="No class needs"):
        adj.write_adjudication_sheet(gate)
    put(gate.v2 / "sam.csv", made_up("sam"))
    with pytest.raises(ValueError, match="holds v2 files"):
        run(gate)


def test_both_label_hashes_are_required_and_checked(tmp_path):
    gate = cohort(tmp_path, lock=False)
    for go in (False, True):
        with pytest.raises(ValueError, match="aalef.csv.sha256 is missing"):
            run(gate, go=go)
    (gate.v1 / "sam.csv.sha256").unlink()
    with pytest.raises(ValueError, match="sam.csv.sha256 is missing"):
        adj.lock(gate)
    assert not (gate.v1 / "aalef.csv.sha256").exists()
    (gate.v1 / "sam.csv.sha256").write_text(f"{adj.sha(gate.v1 / 'sam.csv')}  sam.csv\n")
    adj.lock(gate)
    for labeller in ("sam", "aalef"):
        path = gate.v1 / f"{labeller}.csv"
        before = path.read_bytes()
        path.write_bytes(before + b"\n")
        with pytest.raises(ValueError, match="changed after it was locked"):
            run(gate)
        path.write_bytes(before)
    assert not gate.attempt.exists()


def test_locks_the_files_the_labelling_page_writes(tmp_path):
    share, out = tmp_path / "share", tmp_path / "v1"
    share.mkdir()
    sheet.create_sheet(share / "sam.csv", "sam", IDS)
    png = b"made up"
    record = ["chip_id,status,rgb_sha256,fc_sha256"]
    for chip in IDS:
        if chip in OK:
            (share / f"{chip}_rgb.png").write_bytes(png)
            (share / f"{chip}_fc.png").write_bytes(png)
            digest = adj.sha(share / f"{chip}_fc.png")
            record.append(f"{chip},ok,{digest},{digest}")
        else:
            record.append(f"{chip},excluded,,")
    (tmp_path / "record.csv").write_text("\n".join(record) + "\n")
    manifest = tmp_path / "centres.json"
    shutil.copyfile(adj.CENTRES, manifest)
    put(out / "sam.working.csv", made_up("sam"))
    assert label_page.Labels(share, out, manifest, tmp_path / "record.csv").finish()["ok"]
    gate = cohort(tmp_path, lock=False)
    for name in ("sam.csv", "sam.csv.sha256"):
        shutil.copyfile(out / name, gate.v1 / name)
    adj.lock(gate)


@pytest.mark.parametrize(("change", "error"), [
    ({"chip": "unbuilt", "cloud_or_nodata": "0", "note": ""}, "no image"),
    ({"chip": "built", "note": "", "cloud_or_nodata": "1"}, "without a reason"),
    ({"chip": "built", "dominant_class": "?"}, "not \\?"),
])
def test_lock_validation(tmp_path, change, error):
    change = dict(change)
    target = OK[0] if change.pop("chip") == "built" else next(c for c in IDS if c not in OK)
    def edit(row):
        if row["chip_id"] == target:
            row.update(change)
            row.update(dict.fromkeys(sheet.PRESENCE, "" if row["cloud_or_nodata"] == "1" else "0"))
    with pytest.raises(ValueError, match=error):
        cohort(tmp_path, edit)


# Scored once, and the run itself


def test_crash_after_the_attempt_uses_it_up(tmp_path):
    gate = cohort(tmp_path)
    good = model()
    def dies(pixels, row, npz_sha):
        if row["chip_id"] == OK[2]:
            raise RuntimeError("made-up crash")
        return good(pixels, row, npz_sha)
    with pytest.raises(RuntimeError):
        run(gate, predictor=dies)
    failed = json.loads((gate.results / "report.json").read_text())
    assert failed["verdict"] == "INVALID RUN" and failed["predicted"] == 2 and "metrics" not in failed
    with pytest.raises(ValueError, match="Already scored"):
        run(gate)


@pytest.mark.parametrize("bad", [{}, dict.fromkeys(CLASSES, float("nan")), dict.fromkeys(CLASSES[:4], 0.5)])
def test_missing_or_broken_output_invalidates_the_run(tmp_path, bad):
    gate = cohort(tmp_path)
    good = model()
    with pytest.raises(ValueError, match="Invalid model output"):
        run(gate, predictor=lambda p, row, s: bad if row["chip_id"] == OK[-1] else good(p, row, s))
    assert json.loads((gate.results / "report.json").read_text())["verdict"] == "INVALID RUN"


def test_probe_and_chip_faults_do_not_use_the_attempt(tmp_path):
    gate = cohort(tmp_path)
    with pytest.raises(ValueError, match="Invalid model output"):
        run(gate, predictor=lambda *a: {})
    (gate.data / f"{OK[5]}.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from the build record"):
        run(gate)
    assert not gate.attempt.exists()


def test_the_real_cohort_cannot_be_redirected(tmp_path):
    with pytest.raises(ValueError, match="only runs the shipped model"):
        score.run(adj.Gate(), go=True, predictor=model())
    for gate in (adj.Gate(attempt=tmp_path / "elsewhere.json"),
                 adj.Gate(root=tmp_path / "copy", attempt=tmp_path / "elsewhere.json")):
        with pytest.raises(ValueError, match="fixed location"):
            score.run(gate, go=True, predictor=model(), worldcover=no_map)


def test_cli_refuses_without_writing(tmp_path, capsys):
    with pytest.raises(SystemExit):
        adj.main(["agreement"], gate=cohort(tmp_path, lock=False))
    assert "REFUSED" in capsys.readouterr().err


# Grid, map and pinned inputs


def test_chip_grid_matches_the_live_window(tmp_path):
    lon, lat = 77.5612, 12.9534
    crs = CRS.from_epsg(32643)
    (x,), (y,) = transform("EPSG:4326", crs, [lon], [lat])
    path = tmp_path / "asset.tif"
    west, north = (x // 10 - 200) * 10, (y // 10 + 200) * 10
    with rasterio.open(path, "w", driver="GTiff", height=400, width=400, count=1, dtype="uint16",
                       crs=crs, transform=from_origin(west, north, 10, 10)) as dst:
        dst.write(np.zeros((1, 400, 400), np.uint16))
    with rasterio.open(path) as src:  # the same index-and-window steps as fresh._read_band
        row, col = src.index(x, y)
        expected = src.window_transform(fresh.Window(col - 60, row - 60, 120, 120))
    assert score.chip_grid("S2B_43PGQ_20260101_0_L2A", lon, lat) == (crs, expected)
    with pytest.raises(ValueError, match="UTM zone"):
        score.chip_grid("something-else", lon, lat)


def test_worldcover_counts_on_a_made_up_tile(tmp_path):
    row = {"lat": "12.95", "lon": "77.56", "item_id": "S2B_43PGQ_x"}
    def tile(codes):
        with rasterio.open(tmp_path / "N12E075.tif", "w", driver="GTiff", height=100, width=100, count=1,
                           dtype="uint8", crs="EPSG:4326", transform=from_origin(77.5, 13.0, 0.001, 0.001)) as dst:
            dst.write(np.full((1, 100, 100), codes, np.uint8))
        return score.worldcover_counts(row, str(tmp_path / "{tile}.tif"))
    assert tile(95) == {"full": True, "counts": {"trees": 14400, "shrub_grass": 0, "cropland": 0, "built": 0, "water": 0}}
    assert not tile(0)["full"]


@pytest.mark.parametrize(("pixels", "present"), [(720, 1), (719, 0)])
def test_worldcover_presence_is_five_percent(pixels, present):
    rows = {"a": {f"{name}_present": "1" for name in CLASSES}}
    maps = {"a": {"full": True, "counts": dict.fromkeys(CLASSES, pixels)}}
    assert score.worldcover_report(rows, ["a"], maps)["per_class"]["water"]["agreement"] == present


def test_command_line_output(tmp_path, monkeypatch, capsys):
    gate = cohort(tmp_path)
    real_run = score.run
    monkeypatch.setattr(score, "run", lambda *, go: real_run(gate, go=go, predictor=model(), worldcover=no_map))
    score.main([])
    assert "Input checks passed" in capsys.readouterr().out and not gate.attempt.exists()
    score.main(["--go"])
    assert "**PASS**" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        score.main([])
    assert "STOPPED: Already scored" in capsys.readouterr().err


@pytest.mark.parametrize("leftover", ["results/REPORT.md", "private/worldcover.json"])
def test_a_leftover_output_stops_before_the_attempt(tmp_path, leftover):
    gate = cohort(tmp_path)
    folder, name = leftover.split("/")
    adj.create((gate.results if folder == "results" else gate.labels / "score") / name, "old")
    with pytest.raises(ValueError, match="Already scored"):
        run(gate)
    assert not gate.attempt.exists()


def test_regional_ap_needs_both_outcomes_and_ten_positives():
    chips = [f"c{n}" for n in range(60)]
    region = {chip: ("ten" if n < 20 else "nine" if n < 40 else "allpositive") for n, chip in enumerate(chips)}
    positive = {*chips[:10], *chips[20:29], *chips[40:]}
    sam = {chip: {f"{name}_present": str(int(chip in positive)) for name in CLASSES} for chip in chips}
    metrics = score.score_metrics(sam, chips, {c: {"region": r} for c, r in region.items()},
                                  {chip: dict.fromkeys(CLASSES, 0.5) for chip in chips})
    assert metrics["per_class"]["water"]["regional_ap"] == {"ten": 0.5}
