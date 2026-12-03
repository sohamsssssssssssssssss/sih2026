"""Grounding V1 live provider for the parity-gated Mac runtime."""
from PIL import Image

from core.adapter_domain import INPUT_REFUSAL, domain_label, tested_expression
from core.grounding import GROUNDING_MAX_TOKENS, GROUNDING_NO_ANSWER, GROUNDING_PROMPT, GROUNDING_TOOL, grounding_expression, parse_box
from models.base import Model, ModelReadiness
from models.mac_adapters import ADAPTERS, SHARED_MPS, UNAVAILABLE, mps_readiness

ADAPTER_SHA = ADAPTERS["grounding"].weight
# The adapter was trained only on 800x800 tiles; its boxes drift on other input sizes.
TRAINED_SIZE = (800, 800)


class GroundingAdapter(Model):
    name = GROUNDING_TOOL
    version = f"grounding-v1@{ADAPTER_SHA}"

    def readiness(self):
        import sys

        if sys.platform != "darwin":
            return ModelReadiness(False, "MAC_PARITY_UNAVAILABLE", f"{UNAVAILABLE}. This adapter serves through Apple MPS.")
        return mps_readiness("grounding")

    def infer(self, image_paths, question, *, declared_aerial=False):
        if len(image_paths) != 1:
            raise ValueError("Grounding requires one optical image.")
        ready = self.readiness()
        if not ready.available:
            raise RuntimeError(ready.detail)
        expression = grounding_expression(question)
        with Image.open(image_paths[0]) as source:
            if len(source.getbands()) > 3:
                return {"answer": INPUT_REFUSAL, "evidence": []}
            rgb = source.mode == "RGB"
            image = source.convert("RGB")
        if image.size != TRAINED_SIZE:  # boxes are normalized, so a stretch maps back to any original size
            image = image.resize(TRAINED_SIZE, Image.BICUBIC)
        domain = domain_label(rgb=rgb, declared_aerial=declared_aerial, tested=tested_expression(expression))
        raw = SHARED_MPS.predict("grounding", [image], GROUNDING_PROMPT.format(expression=expression), GROUNDING_MAX_TOKENS)
        box = parse_box(raw)
        metadata = {"type": "grounding", "domain": domain, "adapter_sha256": ADAPTER_SHA,
                    "outcome": "located" if box else "malformed"}
        if box is None:
            return {"answer": GROUNDING_NO_ANSWER, "evidence": [metadata]}
        return {"answer": "Located the requested object.", "evidence": [metadata, {
            "type": "bounding_box", "label": expression, "coordinates": box, "coordinate_space": "normalized_xyxy",
        }]}
