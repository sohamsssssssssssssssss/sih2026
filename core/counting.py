"""Counting V2 question normalization and the registered integer parser."""
import re

COUNTING = "counting"
COUNTING_TOOL = "qwen-counting-v2"
REPLY_LIMIT = 999
MAX_NEW_TOKENS = 8
COUNT_UNSUPPORTED_CLASS = "No answer: ask to count a single object class in the image."
COUNT_MALFORMED = "No answer: the counting adapter returned a malformed reply."

COUNT_QUESTION = re.compile(r"\b(?:how\s+many|number\s+of|count|counting)\b", re.I)
_PROMPT = "How many {category} are in this image? Answer with one integer."
_CATEGORIES = {
    "airplane": "airplanes|plane|planes",
    "airport": "airports",
    "baseball field": "baseball fields",
    "basketball court": "basketball courts",
    "bridge": "bridges",
    "chimney": "chimneys",
    "dam": "dams",
    "expressway service area": "expressway service areas",
    "expressway toll station": "expressway toll stations",
    "golf field": "golf fields",
    "ground track field": "ground track fields",
    "harbor": "harbors|harbour|harbours",
    "overpass": "overpasses",
    "ship": "ships",
    "stadium": "stadiums|stadia",
    "storage tank": "storage tanks|tank|tanks",
    "tennis court": "tennis courts",
    "train station": "train stations",
    "vehicle": "vehicles",
    "windmill": "windmills",
}
_ALIASES = {alias: category for category, aliases in _CATEGORIES.items()
            for alias in (category, *aliases.split("|"))}
_SUFFIX = re.compile(
    r"(?:\s+(?:are(?:\s+there|\s+visible)?|can\s+you\s+see))?"
    r"(?:\s+(?:in|on)\s+(?:this|the)\s+(?:image|scene|tile))?[.?!]*$"
)


def requested_class(question: str) -> str | None:
    match = COUNT_QUESTION.search(question)
    if match is None:
        return None
    noun = " ".join(question[match.end():].lower().split())
    noun = noun.removesuffix("? answer with one integer.")
    noun = _SUFFIX.sub("", noun).removeprefix("the ")
    if re.fullmatch(r"[a-z][a-z0-9 -]*", noun) and not re.search(r"\b(?:and|or|of|in|on|are|is|with)\b", noun):
        return _ALIASES.get(noun, noun)
    return None


def category_for(question: str) -> str | None:
    noun = requested_class(question)
    return noun if noun in _CATEGORIES else None


def count_prompt(category: str) -> str:
    return _PROMPT.format(category=category)


def parse_count(reply: str) -> int | None:
    token = reply.strip()
    if not re.fullmatch(r"[0-9]+", token):
        return None
    significant = token.lstrip("0")
    if len(significant) > len(str(REPLY_LIMIT)):
        return None
    value = int(significant or "0")
    return value if value <= REPLY_LIMIT else None
