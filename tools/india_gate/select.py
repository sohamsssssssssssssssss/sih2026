"""Sample offline chip centres from registered WGS84 boxes."""

import argparse
import json
from math import asin, cos, degrees, isfinite, radians, sin, sqrt
from pathlib import Path
from random import Random
import re

import yaml


CONFIG = Path(__file__).with_name("regions.yaml")
REGION_ID = re.compile(r"[a-z][a-z0-9]*")
CHIP_ID = re.compile(r"IG-[a-z][a-z0-9]*-[0-9]{4}")


def _distance_km(a, b):
    lat1, lon1 = map(radians, a)
    lat2, lon2 = map(radians, b)
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * asin(sqrt(min(1, h)))


def sample_locations(regions, chips_per_region, seed, min_spacing_km=2):
    if type(chips_per_region) is not int or not 1 <= chips_per_region <= 9999:
        raise ValueError("chips_per_region must be an integer from 1 to 9999")
    if not isfinite(min_spacing_km) or min_spacing_km <= 0:
        raise ValueError("min_spacing_km must be positive and finite")
    if not regions or any(not REGION_ID.fullmatch(region) for region in regions):
        raise ValueError("Supply at least one region with a lowercase alphanumeric ID")
    rng = Random(seed)
    chips = []
    for region, (west, south, east, north) in sorted(regions.items()):
        if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
            raise ValueError(f"{region}: invalid WGS84 bbox")
        south_sin, north_sin = sin(radians(south)), sin(radians(north))
        points = []
        for _ in range(1000 * chips_per_region):
            lon = rng.uniform(west, east)
            lat = degrees(asin(rng.uniform(south_sin, north_sin)))
            if all(_distance_km((lat, lon), previous) >= min_spacing_km for previous in points):
                points.append((lat, lon))
                chips.append({"chip_id": f"IG-{region}-{len(points):04d}",
                              "region": region, "lat": lat, "lon": lon})
                if len(points) == chips_per_region:
                    break
        else:
            raise ValueError(f"{region}: could not place {chips_per_region} separated centres")
    return {"seed": seed, "chips_per_region": chips_per_region,
            "min_spacing_km": min_spacing_km, "chips": chips}


def load_config(path=CONFIG):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_chip_ids(path, *, subset=False):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = document["chip_ids"] if subset else [row["chip_id"] for row in document["chips"]]
    if any(not isinstance(chip, str) or not CHIP_ID.fullmatch(chip) for chip in ids):
        raise ValueError(f"{path}: invalid chip_id")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate chip_id")
    return ids


def write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(document, output, indent=2, allow_nan=False)
        output.write("\n")


def fetch_chip(*args, **kwargs):
    raise NotImplementedError("run only after gate is sealed")


def render_chip(*args, **kwargs):
    raise NotImplementedError("run only after gate is sealed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    manifest = sample_locations(config["regions"], config["chips_per_region"],
                                config["selection_seed"], config["min_spacing_km"])
    write_json(args.manifest, manifest)


if __name__ == "__main__":
    main()
