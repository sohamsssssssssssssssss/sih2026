"""CHANGE-V2 reproduction rule for the retrained (checkpoint-saving) model.

  python -m change.repro_check results/change-v2/results.json results/change-v2-repro/results.json

The retrained model is the gated model only if it passes all four CHANGE-V2 conditions AND its pooled test F1 is
within 0.03 of the gated run's. Otherwise it is not shipped.
"""
import json
import sys

TOLERANCE = 0.03


def check(gated, retrained):
    f1 = (gated["pooled"]["model"]["f1"], retrained["pooled"]["model"]["f1"])
    ok = retrained["gate"]["outcome"] == "PASS" and abs(f1[0] - f1[1]) <= TOLERANCE
    return {"reproduced": ok, "gate_outcome": retrained["gate"]["outcome"], "failed": retrained["gate"]["failed"],
            "gated_f1": f1[0], "retrained_f1": f1[1], "abs_diff": abs(f1[0] - f1[1]), "tolerance": TOLERANCE}


if __name__ == "__main__":
    verdict = check(*(json.load(open(path)) for path in sys.argv[1:3]))
    print(json.dumps(verdict, indent=1))
    sys.exit(0 if verdict["reproduced"] else 1)
