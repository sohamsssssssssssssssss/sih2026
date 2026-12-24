import csv
import json
from math import isclose

import pytest

from tools.india_gate import agree, select, sheet, subset


CHIPS = [f"IG-example-{index:04d}" for index in range(1, 9)]
EXPECTED_COLUMNS = (
    "chip_id", "labeller", "trees_present", "shrub_grass_present",
    "cropland_present", "built_present", "water_present", "dominant_class",
    "cloud_or_nodata", "note",
)


def test_select_is_seeded_and_order_independent():
    boxes = {"west": [70, 25, 71, 26], "east": [90, 25, 91, 26]}
    manifest = select.sample_locations(boxes, 4, seed=17)
    assert manifest == select.sample_locations(dict(reversed(list(boxes.items()))), 4, seed=17)
    assert manifest != select.sample_locations(boxes, 4, seed=18)
    assert [row["chip_id"] for row in manifest["chips"][:4]] == [
        f"IG-east-{index:04d}" for index in range(1, 5)
    ]
    for row in manifest["chips"]:
        w, s, e, n = boxes[row["region"]]
        assert w < row["lon"] < e and s < row["lat"] < n
        for other in manifest["chips"]:
            if other["region"] == row["region"] and other["chip_id"] != row["chip_id"]:
                assert select._distance_km((row["lat"], row["lon"]),
                                           (other["lat"], other["lon"])) >= 2


def test_select_rejects_invalid_or_impossible_bbox():
    with pytest.raises(ValueError, match="invalid WGS84"):
        select.sample_locations({"bad": [70, 26, 71, 25]}, 1, seed=17)
    with pytest.raises(ValueError, match="could not place"):
        select.sample_locations({"tiny": [70, 25, 70.0001, 25.0001]}, 2, seed=17)


@pytest.mark.parametrize(("n", "expected"), [(0, 0), (1, 0), (2, 1), (7, 2), (8, 2)])
def test_subset_size_and_determinism(n, expected):
    ids = CHIPS[:n]
    selected = subset.sample_subset(ids, seed=26168)
    assert selected == subset.sample_subset(list(reversed(ids)), seed=26168)
    assert len(selected) == expected and len(set(selected)) == expected
    assert set(selected) <= set(ids)


def test_sheet_columns_and_assigned_rows(tmp_path):
    path = tmp_path / "aalef.csv"
    chip_ids = subset.sample_subset(CHIPS, seed=26168)
    sheet.create_sheet(path, "aalef", chip_ids)
    with path.open(newline="") as source:
        rows = list(csv.reader(source))
    assert tuple(rows[0]) == EXPECTED_COLUMNS
    assert rows[1:] == [[chip, "aalef", "", "", "", "", "", "", "", ""] for chip in chip_ids]
    with pytest.raises(FileExistsError):
        sheet.create_sheet(path, "aalef", chip_ids)


def filled(chip, labeller="sam", **changes):
    row = dict.fromkeys(EXPECTED_COLUMNS, "0")
    row.update(chip_id=chip, labeller=labeller, trees_present="1", dominant_class="trees", note="")
    row.update(changes)
    return row


def write_rows(path, rows, fields=EXPECTED_COLUMNS):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize(("changes", "error"), [
    ({"chip_id": "IG-other-0001"}, "unexpected chip_id"),
    ({"labeller": "aalef"}, "labeller"),
    ({"built_present": "maybe"}, "built_present"),
    ({"built_present": ""}, "built_present"),
    ({"cloud_or_nodata": "?"}, "cloud_or_nodata"),
    ({"dominant_class": "wetland"}, "dominant_class"),
    ({"dominant_class": "built"}, "dominant_class"),
    ({"dominant_class": "built", "built_present": "?"}, "dominant_class"),
])
def test_validate_rejects_bad_values(tmp_path, changes, error):
    path = tmp_path / "sam.csv"
    corrupt = filled(CHIPS[0])
    corrupt.update(changes)
    write_rows(path, [corrupt])
    with pytest.raises(ValueError, match=error):
        sheet.validate(path, "sam", CHIPS[:1])


@pytest.mark.parametrize(("fault", "error"), [
    ("duplicate", "duplicate chip_id"), ("missing", "Missing chip_ids"),
    ("column", "CSV columns"), ("reordered", "CSV columns"),
    ("too_short", "wrong number of fields"), ("too_long", "wrong number of fields"),
])
def test_validate_rejects_bad_rows_or_header(tmp_path, fault, error):
    path = tmp_path / "sam.csv"
    rows = [filled(chip) for chip in CHIPS[:2]]
    if fault == "duplicate":
        rows[1] = rows[0]
    if fault == "missing":
        rows.pop()
    fields = EXPECTED_COLUMNS[:-1] if fault == "column" else EXPECTED_COLUMNS
    if fault == "reordered":
        fields = EXPECTED_COLUMNS[::-1]
    write_rows(path, rows, fields)
    if fault in {"too_short", "too_long"}:
        with path.open("a", encoding="utf-8") as output:
            output.write("unused\n" if fault == "too_short" else "," * 11 + "\n")
    with pytest.raises(ValueError, match=error):
        sheet.validate(path, "sam", CHIPS[:2])


def test_validate_accepts_uncertainty_and_exclusion(tmp_path):
    path = tmp_path / "sam.csv"
    rows = [filled(CHIPS[0], dominant_class="", trees_present="?"),
            filled(CHIPS[1], **dict.fromkeys(sheet.PRESENCE, ""),
                   cloud_or_nodata="1", dominant_class="", note="Cloud, cannot see ground")]
    write_rows(path, rows)
    assert sheet.validate(path, "sam", CHIPS[:2]) == dict(zip(CHIPS[:2], rows))


@pytest.mark.parametrize(("left", "right", "expected"), [
    ("0101", "0101", 1.0),
    ("0011", "0101", 0.0),
    ("11100", "11000", 8 / 13),
    ("000", "000", None),
    ("", "", None),
])
def test_kappa(left, right, expected):
    actual = agree.cohen_kappa(left, right)
    if expected is None:
        assert actual is None
    else:
        assert isclose(actual, expected)


def test_agreement_pairs_by_id_and_omits_unknowns_and_flags():
    sam = {chip: filled(chip) for chip in CHIPS[:5]}
    aalef = {
        CHIPS[3]: filled(CHIPS[3], "aalef", cloud_or_nodata="1"),
        CHIPS[2]: filled(CHIPS[2], "aalef", trees_present="?", dominant_class=""),
        CHIPS[1]: filled(CHIPS[1], "aalef", dominant_class="water", water_present="1"),
        CHIPS[0]: filled(CHIPS[0], "aalef"),
    }
    sam[CHIPS[1]].update(trees_present="0", dominant_class="built", built_present="1")
    result = agree.agreement(sam, aalef)
    assert result["subset_n"] == 4 and result["excluded_n"] == 1
    assert result["per_class"]["trees"] == {
        "kappa": 0.0, "n": 2, "sam_positive": 1, "aalef_positive": 2,
        "sam_negative": 1, "aalef_negative": 0, "status": "insufficient_support", "adjudication_chip_ids": [],
    }
    assert result["dominant_class"] == {"agreement": 0.5, "n": 2}


@pytest.mark.parametrize(("field", "value"), [
    ("trees_present", "?"), ("water_present", "0"), ("built_present", "1"),
    ("dominant_class", "?"),
])
def test_excluded_class_cells_must_be_blank(tmp_path, field, value):
    path = tmp_path / "sam.csv"
    row = filled(CHIPS[0], **dict.fromkeys(sheet.PRESENCE, ""),
                 cloud_or_nodata="1", dominant_class="")
    row[field] = value
    write_rows(path, [row])
    with pytest.raises(ValueError, match="excluded rows require blank"):
        sheet.validate(path, "sam", CHIPS[:1])


@pytest.mark.parametrize(("left", "right", "status", "mismatches"), [
    ("1111100000", "1101010010", "adjudicate", [3, 5, 6, 9]),
    ("1111100000", "0111110000", "sufficient", []),
    ("1111100000", "1111100000", "sufficient", []),
])
def test_agreement_identifies_only_supported_disagreements(left, right, status, mismatches):
    ids = [f"IG-example-{index:04d}" for index in range(1, 11)]
    sam = {chip: filled(chip, trees_present=value, dominant_class="")
           for chip, value in zip(ids, left)}
    aalef = {chip: filled(chip, "aalef", trees_present=value, dominant_class="")
             for chip, value in zip(ids, right)}
    result = agree.agreement(sam, aalef)["per_class"]["trees"]
    assert result["status"] == status
    assert result["adjudication_chip_ids"] == [ids[index - 1] for index in mismatches]


def test_offline_cli_workflow_and_guarded_stubs(tmp_path, capsys):
    config = tmp_path / "synthetic.yaml"
    config.write_text("selection_seed: 17\nsubset_seed: 23\nchips_per_region: 8\n"
                      "min_spacing_km: 2\nregions:\n  example: [70, 25, 71, 26]\n")
    manifest = tmp_path / "manifest.json"
    assignment = tmp_path / "subset.json"
    sam, aalef = tmp_path / "sam.csv", tmp_path / "aalef.csv"
    select.main([str(manifest), "--config", str(config)])
    subset.main([str(manifest), str(assignment), "--config", str(config)])
    assigned = json.loads(assignment.read_text())["chip_ids"]
    assert assigned == subset.sample_subset(CHIPS, 23)
    sheet.main(["create", "sam", str(manifest), str(sam)])
    sheet.main(["create", "aalef", str(assignment), str(aalef)])
    write_rows(sam, [filled(chip) for chip in CHIPS])
    write_rows(aalef, [filled(chip, "aalef") for chip in assigned])
    sheet.main(["validate", "sam", str(manifest), str(sam)])
    agree.main(list(map(str, (manifest, assignment, sam, aalef))))
    assert json.loads(capsys.readouterr().out)["dominant_class"] == {"agreement": 1, "n": 2}
    for operation in (select.fetch_chip, select.render_chip):
        with pytest.raises(NotImplementedError, match="^run only after gate is sealed$"):
            operation()
