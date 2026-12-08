"""Rule-based domain labels for image adapters. These rules do not classify imagery."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re

VALIDATED = "validated domain"
UNVERIFIED = "outside tested domain, unverified"
AERIAL_SOURCE = "uploaded image (declared optical aerial/satellite)"
UPLOADED_IMAGE = "uploaded image"
INPUT_REFUSAL = "No answer: counting and grounding require optical imagery. SAR and multispectral inputs are unsupported."
RULES_NOTE = ("Domain labels use rules, not a learned detector: the input must be three-channel RGB, "
              "declared optical aerial or satellite imagery, and use vocabulary tested by its gate.")
VOCABULARY = Path(__file__).resolve().parents[1] / "configs/grounding_test_vocabulary.json"


def normalized_phrase(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


@lru_cache(maxsize=1)
def grounding_vocabulary():
    return frozenset(json.loads(VOCABULARY.read_bytes())["normalized_expression_sha256"])


def tested_expression(expression: str) -> bool:
    return sha256(normalized_phrase(expression).encode()).hexdigest() in grounding_vocabulary()


def domain_label(*, rgb: bool, declared_aerial: bool, tested: bool) -> str:
    return VALIDATED if rgb and declared_aerial and tested else UNVERIFIED


def refused_input(sensor: str, bands: tuple[str, ...]) -> bool:
    optical = {"red", "green", "blue", "B04", "B03", "B02", "gray", "display-1", "display-2", "display-3"}
    return sensor in {"S1", "S1S2"} or len(bands) > 3 or bool(set(bands) - optical)
