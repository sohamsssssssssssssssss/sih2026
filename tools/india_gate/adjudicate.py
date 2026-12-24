"""Lock the two label sheets, report agreement and run the registered adjudication.

No path options: the real sheets live at one fixed place. Tests build their own ``Gate``.
"""

import argparse
import csv
from dataclasses import dataclass, field
import hashlib
import io
import json
import os
from pathlib import Path

from core.tools.landcover import CLASSES

from . import sheet
from .agree import agreement
from .select import load_chip_ids

REPO = Path(__file__).resolve().parents[2]
CENTRES = REPO / "docs/india-gate/chip-centres-v2.json"
SUBSET = REPO / "docs/india-gate/aalef-subset-v2.json"
REAL_ROOT = Path.home() / "sih2026-india-gate"
REAL_ATTEMPT = Path.home() / ".satquery/india-gate-v2.attempt.json"
REAL_RESULTS = REPO / "results/india-gate-v2"
RECORD_SHA = "c83232fa73024671749fbbccfb68a6797fe7dbc86ca6eeb7885cb720792aeed7"

DISAGREEMENT_COLUMNS = ("chip_id", "class", "final_label")
CLARIFICATION_COLUMNS = ("class", "clarification", "applied_to_all_usable_chips")


@dataclass
class Gate:
    """Where one cohort lives. ``Gate()`` is the real one."""

    root: Path = field(default_factory=lambda: REAL_ROOT)
    attempt: Path = field(default_factory=lambda: REAL_ATTEMPT)
    results: Path = field(default_factory=lambda: REAL_RESULTS)
    record_sha: str = RECORD_SHA
    ok_chips: int = 253

    def __post_init__(self):
        self.labels = self.root / "labels/india-gate"
        self.v1, self.v2 = self.labels / "v1", self.labels / "v2"
        self.data = self.root / "data/india-gate"

    @property
    def real(self):
        return self == Gate()


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def create(path, text):
    """Write a new file durably; fails if it exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as output:
        output.write(text)
        output.flush()
        os.fsync(output.fileno())


def table(path, columns, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    create(path, buffer.getvalue())


def read_table(path, columns):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if tuple(reader.fieldnames or ()) != columns:
            raise ValueError(f"{path}: columns must be {','.join(columns)}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path}: a row has the wrong number of fields")
    return rows


def build_record(gate):
    """The frozen build rows for the registered v2 centres."""
    path = gate.data / "build_manifest.csv"
    if sha(path) != gate.record_sha:
        raise ValueError(f"{path} is not the build record pinned by the gate")
    with path.open(encoding="utf-8", newline="") as source:
        rows = {row["chip_id"]: row for row in csv.DictReader(source)}
    ids = load_chip_ids(CENTRES)
    if any(rows.get(chip, {}).get("status") not in ("ok", "excluded") for chip in ids):
        raise ValueError("The build record does not cover every registered centre")
    rows = {chip: rows[chip] for chip in ids}
    if sum(row["status"] == "ok" for row in rows.values()) != gate.ok_chips:
        raise ValueError(f"The build record must have {gate.ok_chips} ok chips")
    return rows


def assigned_ids(labeller):
    return load_chip_ids(SUBSET, subset=True) if labeller == "aalef" else load_chip_ids(CENTRES)


def check_sheet(path, labeller, record):
    """``sheet.validate`` plus the rules that must hold before a sheet may be locked."""
    rows = sheet.validate(path, labeller, assigned_ids(labeller))
    for chip, row in rows.items():
        excluded = row["cloud_or_nodata"] == "1"
        if record[chip]["status"] != "ok" and not excluded:
            raise ValueError(f"{path}: {chip} has no image, so it must have cloud_or_nodata=1")
        if excluded and not row["note"].strip():
            raise ValueError(f"{path}: {chip} is excluded without a reason in note")
        if row["dominant_class"] == "?":
            raise ValueError(f"{path}: {chip}: dominant_class must be blank or a class, not ?")
    return rows


def _sidecar(path):
    return path.with_name(path.name + ".sha256")


def _verify_sidecar(path):
    side = _sidecar(path)
    if not side.is_file():
        raise ValueError(f"Not locked: {side} is missing")
    if side.read_text().split()[:1] != [sha(path)]:
        raise ValueError(f"{path} changed after it was locked")


def lock(gate):
    """Sam's sheet is locked by the labelling page's Finish button; this locks Aalef's."""
    record = build_record(gate)
    sam, aalef = gate.v1 / "sam.csv", gate.v1 / "aalef.csv"
    check_sheet(sam, "sam", record)
    _verify_sidecar(sam)
    check_sheet(aalef, "aalef", record)
    if not _sidecar(aalef).exists():
        create(_sidecar(aalef), f"{sha(aalef)}  {aalef.name}\n")
    _verify_sidecar(aalef)
    return {"sam_v1": sha(sam), "aalef_v1": sha(aalef)}


def load_v1(gate):
    """Both locked original sheets. Never creates anything."""
    record = build_record(gate)
    sheets = []
    for labeller in sheet.LABELLERS:
        path = gate.v1 / f"{labeller}.csv"
        sheets.append(check_sheet(path, labeller, record))
        _verify_sidecar(path)
    return record, *sheets


def unreliable(report):
    return [name for name, entry in report["per_class"].items() if entry["status"] == "insufficient_support"]


def disagreements(report):
    """(chip, class) pairs to review, in class then chip order."""
    return [(chip, name) for name in CLASSES
            for chip in report["per_class"][name]["adjudication_chip_ids"]]


def triggered(report):
    return [name for name in CLASSES if report["per_class"][name]["status"] == "adjudicate"]


def _required(gate):
    _, sam, aalef = load_v1(gate)
    report = agreement(sam, aalef)
    if failed := unreliable(report):
        raise ValueError(f"INCONCLUSIVE (labelling reliability) for {', '.join(failed)}; "
                         "no adjudication. Run the scorer to record the verdict.")
    if not triggered(report):
        raise ValueError("No class needs adjudication; go straight to scoring with the v1 sheets")
    return sam, aalef, report


def write_adjudication_sheet(gate):
    _, _, report = _required(gate)
    path = gate.v2 / "adjudication.csv"
    table(path, DISAGREEMENT_COLUMNS,
          ({"chip_id": chip, "class": name, "final_label": ""} for chip, name in disagreements(report)))
    table(gate.v2 / "clarifications.csv", CLARIFICATION_COLUMNS,
          ({"class": name, "clarification": "", "applied_to_all_usable_chips": ""} for name in triggered(report)))
    return path


def _agreed(gate, report):
    path = gate.v2 / "adjudication.csv"
    rows = read_table(path, DISAGREEMENT_COLUMNS)
    agreed = {(row["chip_id"], row["class"]): row["final_label"] for row in rows}
    if len(agreed) != len(rows) or set(agreed) != set(disagreements(report)):
        raise ValueError(f"{path}: rows must be exactly the registered disagreements, once each")
    if any(value not in ("0", "1") for value in agreed.values()):
        raise ValueError(f"{path}: every final_label must be 1 or 0")
    return agreed


def _expected_dominant(original, final):
    name = original["dominant_class"]
    return name if name and final[f"{name}_present"] == "1" else ""


def apply_agreed(gate):
    """Start the v2 sheets: v1 plus the agreed calls. Sam then re-checks the triggered columns."""
    sam, aalef, report = _required(gate)
    agreed = _agreed(gate, report)
    for labeller, rows in (("sam", sam), ("aalef", aalef)):
        final = {chip: dict(row) for chip, row in rows.items()}
        for (chip, name), value in agreed.items():
            final[chip][f"{name}_present"] = value
        for chip, row in final.items():
            row["dominant_class"] = _expected_dominant(rows[chip], row)
        table(gate.v2 / f"{labeller}.csv", sheet.COLUMNS, final.values())


FINAL_FILES = ("sam.csv", "aalef.csv", "adjudication.csv", "clarifications.csv")


def check_final(gate, record, sam, aalef, report):
    """Every registered limit on what adjudication may change. Returns the v2 rows and the log."""
    agreed, classes = _agreed(gate, report), triggered(report)
    path = gate.v2 / "clarifications.csv"
    rows = read_table(path, CLARIFICATION_COLUMNS)
    if sorted(row["class"] for row in rows) != sorted(classes):
        raise ValueError(f"{path}: one row per triggered class ({', '.join(classes)})")
    for row in rows:
        if not row["clarification"].strip():
            raise ValueError(f"{path}: {row['class']} has no clarification")
        if row["applied_to_all_usable_chips"] != "yes":
            raise ValueError(f"{path}: {row['class']}: Sam has not confirmed (yes) that he applied "
                             "the clarification to all his usable chips")
    finals = []
    for labeller, original in (("sam", sam), ("aalef", aalef)):
        final = check_sheet(gate.v2 / f"{labeller}.csv", labeller, record)
        for chip, row in final.items():
            before = original[chip]
            where = f"v2 {labeller} {chip}"
            if (row["cloud_or_nodata"], row["note"]) != (before["cloud_or_nodata"], before["note"]):
                raise ValueError(f"{where}: exclusion flag and note are fixed")
            for name in CLASSES:
                cell = f"{name}_present"
                if (chip, name) in agreed and before["cloud_or_nodata"] == "0":
                    if row[cell] != agreed[chip, name]:
                        raise ValueError(f"{where}: {cell} must keep the agreed call")
                elif row[cell] != before[cell] and (labeller != "sam" or name not in classes):
                    raise ValueError(f"{where}: {cell} may not change")
            if row["dominant_class"] != _expected_dominant(before, row):
                raise ValueError(f"{where}: dominant_class is kept, or cleared if it is no longer marked 1")
        finals.append(final)
    return finals[0], finals[1], {row["class"]: row["clarification"] for row in rows}


def _final_hashes(gate):
    return "".join(f"{sha(gate.v2 / name)}  {name}\n" for name in FINAL_FILES)


def lock_final(gate):
    sam, aalef, report = _required(gate)
    check_final(gate, build_record(gate), sam, aalef, report)
    create(gate.v2 / "FINAL.sha256", _final_hashes(gate))


def load_final(gate, record, sam, aalef, report):
    """Sam's final sheet, the v2 log and the hashes; refuses while adjudication is incomplete."""
    if not triggered(report):
        if any((gate.v2 / name).exists() for name in FINAL_FILES):
            raise ValueError(f"No class needs adjudication, but {gate.v2} holds v2 files")
        return sam, {}, {}
    lockfile = gate.v2 / "FINAL.sha256"
    if not lockfile.is_file():
        raise ValueError("Adjudication is incomplete: the v2 sheets and log are not locked (lock-final)")
    final, _, clarifications = check_final(gate, record, sam, aalef, report)
    if lockfile.read_text() != _final_hashes(gate):
        raise ValueError("A v2 sheet or the log changed after it was locked")
    return final, clarifications, {f"v2_{name}": sha(gate.v2 / name) for name in FINAL_FILES}


def main(argv=None, gate=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="validate one sheet; writes nothing, prints no label")
    check.add_argument("labeller", choices=sheet.LABELLERS)
    check.add_argument("path", type=Path)
    for name in ("lock", "agreement", "sheet", "apply", "lock-final"):
        commands.add_parser(name)
    args = parser.parse_args(argv)
    gate = gate or Gate()
    try:
        if args.command == "check":
            check_sheet(args.path, args.labeller, build_record(gate))
            print("Sheet is valid.")
        elif args.command == "lock":
            print(json.dumps(lock(gate), indent=2))
        elif args.command == "agreement":
            _, sam, aalef = load_v1(gate)
            report = agreement(sam, aalef)
            for entry in report["per_class"].values():
                entry["disagreements_to_review"] = len(entry.pop("adjudication_chip_ids"))
            print(json.dumps(report, indent=2))
        elif args.command == "sheet":
            print(f"Fill in {write_adjudication_sheet(gate)} and clarifications.csv beside it")
        elif args.command == "apply":
            apply_agreed(gate)
            print(f"Wrote {gate.v2}/sam.csv and aalef.csv")
        else:
            lock_final(gate)
            print(f"Locked {gate.v2}/FINAL.sha256")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"REFUSED: {error}\n")


if __name__ == "__main__":
    main()
