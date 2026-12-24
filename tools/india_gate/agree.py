"""Measure agreement between independently completed labelling sheets."""

import argparse
from collections import Counter
import json
from pathlib import Path

from core.tools.landcover import CLASSES

from .select import load_chip_ids
from .sheet import validate


def kappa_ratio(left, right):
    """Cohen's kappa as exact integers (numerator, positive denominator), or None if undefined."""
    if len(left) != len(right):
        raise ValueError("Kappa requires paired labels")
    n = len(left)
    left_counts, right_counts = Counter(left), Counter(right)
    expected = sum(count * right_counts[label] for label, count in left_counts.items())
    if expected == n * n:
        return None
    observed = sum(a == b for a, b in zip(left, right))
    return n * observed - expected, n * n - expected


def cohen_kappa(left, right):
    ratio = kappa_ratio(left, right)
    return ratio and ratio[0] / ratio[1]


def agreement(sam_rows, aalef_rows):
    pairs = [(chip, sam_rows[chip], aalef) for chip, aalef in aalef_rows.items()]
    included = [(chip, sam, aalef) for chip, sam, aalef in pairs
                if sam["cloud_or_nodata"] == aalef["cloud_or_nodata"] == "0"]
    result = {}
    for name in CLASSES:
        field = f"{name}_present"
        known = [(chip, sam[field], aalef[field]) for chip, sam, aalef in included
                 if sam[field] in {"0", "1"} and aalef[field] in {"0", "1"}]
        _, left, right = zip(*known) if known else ((), (), ())
        kappa = cohen_kappa(left, right)
        supported = min(left.count("1"), left.count("0"), right.count("1"), right.count("0")) >= 5
        status = "sufficient"
        review = []
        if not supported or kappa is None:
            status = "insufficient_support"
        elif 5 * (ratio := kappa_ratio(left, right))[0] < 3 * ratio[1]:  # below 0.60
            status = "adjudicate"
            review = sorted(chip for chip, sam, aalef in known if sam != aalef)
        result[name] = {"kappa": kappa, "n": len(known), "sam_positive": left.count("1"),
                        "aalef_positive": right.count("1"), "sam_negative": left.count("0"),
                        "aalef_negative": right.count("0"), "status": status,
                        "adjudication_chip_ids": review}

    dominant = [(sam["dominant_class"], aalef["dominant_class"]) for _, sam, aalef in included
                if sam["dominant_class"] in CLASSES and aalef["dominant_class"] in CLASSES]
    return {"subset_n": len(pairs), "excluded_n": len(pairs) - len(included),
            "per_class": result,
            "dominant_class": {"agreement": sum(a == b for a, b in dominant) / len(dominant) if dominant else None,
                               "n": len(dominant)}}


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
