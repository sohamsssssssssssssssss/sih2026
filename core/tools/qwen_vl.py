"""Qwen2.5-VL-3B adapter: one answer, no invented confidence."""

from __future__ import annotations

import time
from typing import Any

from core.adapter_domain import UNVERIFIED
from core.schema import Evidence, Query, Scene, ToolResult
from core.tools.base import BaseTool, materialize_paths, yes_no_answer
from core.registry import ToolNeeds

# The router sends single-image questions here only when the B13 worker is not registered (core/router.py).
BASE_REASON = "base model; gated VQA model (B13) not loaded in this profile"


class QwenVLTool(BaseTool):
    name = "qwen2.5vl-3b"
    version = "Qwen/Qwen2.5-VL-3B-Instruct"
    needs = ToolNeeds(sensors=("S2", "S1", "RGB_HR", "S1S2", "UNKNOWN"))

    def run(self, scene: Scene, query: Query, pixels: Any) -> ToolResult:
        started = time.perf_counter()
        try:
            with materialize_paths(pixels, suffix=".png") as paths:
                from orchestrator.registry import get

                result = get(self.name).infer(paths, query.text)
            answer = yes_no_answer(query.text, str(result.get("answer", "")))
            confidence = result.get("confidence")
            raw = (
                float(confidence)
                if isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
                else None
            )
            label = Evidence(kind="text", summary={"type": "vqa", "domain": UNVERIFIED, "model_id": self.version,
                                                   "reason": BASE_REASON})
            return self._result(started, {"answer": answer}, raw_confidence=raw, evidence=(label,))
        except Exception as error:  # noqa: BLE001 - adapters report failures as data
            return self.error_result(error, started)
