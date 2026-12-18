"""Create and validate private land-cover labelling CSVs."""

import argparse
import csv
from pathlib import Path

from core.tools.landcover import CLASSES

from .select import load_chip_ids


LABELLERS = ("sam", "aalef")
PRESENCE = tuple(f"{name}_present" for name in CLASSES)
COLUMNS = ("chip_id", "labeller", *PRESENCE, "dominant_class", "cloud_or_nodata", "note")


def create_sheet(path, labeller, chip_ids):
    if labeller not in LABELLERS:
        raise ValueError(f"Unknown labeller {labeller!r}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows({"chip_id": chip, "labeller": labeller} for chip in chip_ids)


def validate(path, labeller, chip_ids):
    """Check a filled sheet, returning its rows keyed by chip_id."""
    if labeller not in LABELLERS:
        raise ValueError(f"Unknown labeller {labeller!r}")
    expected = set(chip_ids)
    rows = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("CSV columns must match the registered columns and order")
        for row in reader:
            line = f"CSV line {reader.line_num}"
            if None in row or None in row.values():
                raise ValueError(f"{line}: wrong number of fields")
            chip = row["chip_id"]
            if chip not in expected:
                raise ValueError(f"{line}: unexpected chip_id {chip!r}")
            if chip in rows:
                raise ValueError(f"{line}: duplicate chip_id {chip!r}")
            if row["labeller"] != labeller:
                raise ValueError(f"{line}: labeller must be {labeller}")
            if row["cloud_or_nodata"] not in {"1", "0"}:
                raise ValueError(f"{line}: cloud_or_nodata must be 1 or 0")
            if row["cloud_or_nodata"] == "1":
                if any(row[field] for field in (*PRESENCE, "dominant_class")):
                    raise ValueError(f"{line}: excluded rows require blank presence and dominant_class cells")
            else:
                for field in PRESENCE:
                    if row[field] not in {"1", "0", "?"}:
                        raise ValueError(f"{line}: {field} must be 1, 0 or ?")
                dominant = row["dominant_class"]
                if dominant not in {"?", ""} and (dominant not in CLASSES or row[f"{dominant}_present"] != "1"):
                    raise ValueError(f"{line}: dominant_class must be blank, ? or a class marked present")
            rows[chip] = row
    if missing := expected - rows.keys():
        raise ValueError(f"Missing chip_ids: {', '.join(sorted(missing))}")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("create", "validate"))
    parser.add_argument("labeller", choices=LABELLERS)
    parser.add_argument("manifest_or_subset", type=Path)
    parser.add_argument("sheet", type=Path)
    args = parser.parse_args(argv)
    ids = load_chip_ids(args.manifest_or_subset, subset=args.labeller == "aalef")
    action = create_sheet if args.action == "create" else validate
    action(args.sheet, args.labeller, ids)


if __name__ == "__main__":
    main()
