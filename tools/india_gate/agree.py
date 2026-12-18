"""Measure agreement between independently completed labelling sheets."""

import argparse
from collections import Counter
import json
from pathlib import Path

from core.tools.landcover import CLASSES

from .select import load_chip_ids
from .sheet import validate


def cohen_kappa(left, right):
    if len(left) != len(right):
        raise ValueError("Kappa requires paired labels")
    n = len(left)
    left_counts, right_counts = Counter(left), Counter(right)
    expected = sum(count * right_counts[label] for label, count in left_counts.items())
    if expected == n * n:
        return None
    observed = sum(a == b for a, b in zip(left, right))
    return (n * observed - expected) / (n * n - expected)


def agreement(sam_rows, aalef_rows):
    pairs = [(sam_rows[chip], aalef) for chip, aalef in aalef_rows.items()]
    included = [(sam, aalef) for sam, aalef in pairs
                if sam["cloud_or_nodata"] == aalef["cloud_or_nodata"] == "0"]
    result = {}
    for field in (*(f"{name}_present" for name in CLASSES), "dominant_class"):
        known = [(sam[field], aalef[field]) for sam, aalef in included
                 if sam[field] not in {"?", ""} and aalef[field] not in {"?", ""}]
        left, right = zip(*known) if known else ((), ())
        if field == "dominant_class":
            dominant = {"agreement": sum(a == b for a, b in known) / len(known) if known else None,
                        "n": len(known)}
        else:
            result[field.removesuffix("_present")] = {
                "kappa": cohen_kappa(left, right), "n": len(known),
                "sam_positive": left.count("1"), "aalef_positive": right.count("1"),
            }
    return {"subset_n": len(pairs), "excluded_n": len(pairs) - len(included),
            "per_class": result, "dominant_class": dominant}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "subset", "sam_csv", "aalef_csv"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args(argv)
    sam_ids = load_chip_ids(args.manifest)
    aalef_ids = load_chip_ids(args.subset, subset=True)
    if not set(aalef_ids) <= set(sam_ids):
        parser.error("Aalef subset contains chip IDs outside the Sam manifest")
    sam = validate(args.sam_csv, "sam", sam_ids)
    aalef = validate(args.aalef_csv, "aalef", aalef_ids)
    print(json.dumps(agreement(sam, aalef), indent=2))


if __name__ == "__main__":
    main()
