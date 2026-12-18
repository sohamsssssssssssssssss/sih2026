"""Select Aalef's independent random quarter of the frozen manifest."""

import argparse
from pathlib import Path
from random import Random

from .select import CONFIG, load_chip_ids, load_config, write_json


def sample_subset(chip_ids, seed):
    ids = sorted(chip_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate chip_id in manifest")
    return sorted(Random(seed).sample(ids, (len(ids) + 2) // 4))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args(argv)
    seed = load_config(args.config)["subset_seed"]
    write_json(args.output, {"seed": seed, "chip_ids": sample_subset(load_chip_ids(args.manifest), seed)})


if __name__ == "__main__":
    main()
