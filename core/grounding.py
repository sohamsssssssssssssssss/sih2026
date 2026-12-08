"""The registered single-box grounding protocol."""
import json
import os
import re

GROUNDING_TOOL = "qwen-grounding-v1"

def grounding_tool() -> str:
    return GROUNDING_TOOL if any(os.environ.get(name) == "1" for name in
                                 ("SATQUERY_MAC_ADAPTERS", "SATQUERY_MAC_GROUNDING")) else "grounding-dino-swint"
GROUNDING_MAX_TOKENS = 64
GROUNDING_NO_ANSWER = "No answer: the grounding adapter did not return a valid box."
GROUNDING_PROMPT = (
    "Locate the object described by: {expression}. Return exactly one JSON array "
    "[x_min, y_min, x_max, y_max] with integer coordinates normalized to 0–1000. Return no other text."
)


def grounding_expression(question: str) -> str:
    text = question.strip().rstrip("?.").strip()
    return re.sub(r"^(?:please\s+)?(?:locate|find|detect|show me|where (?:is|are))\s+", "", text,
                  flags=re.I).strip()


def parse_box(text: str) -> list[float] | None:
    try:
        box = json.loads(text)
    except ValueError:
        return None
    if (isinstance(box, list) and len(box) == 4
            and all(type(value) is int and 0 <= value <= 1000 for value in box)
            and box[0] < box[2] and box[1] < box[3]):
        return [value / 1000 for value in box]
    return None
