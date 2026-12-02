"""Expose the sealed grounding provider through Ask."""
from time import perf_counter

from core.adapter_domain import AERIAL_SOURCE
from core.registry import ToolNeeds
from core.schema import Evidence
from core.tools.base import BaseTool, materialize_paths
from models.grounding_adapter import ADAPTER_SHA, GroundingAdapter
from orchestrator.registry import get


class GroundingAdapterTool(BaseTool):
    name = GroundingAdapter.name
    version = GroundingAdapter.version
    needs = ToolNeeds(sensors=("RGB_HR", "S2", "UNKNOWN"))

    @property
    def unavailable_reason(self):
        return get(self.name).readiness().detail

    def run(self, scene, query, pixels):
        started = perf_counter()
        try:
            with materialize_paths(pixels, count=1) as paths:
                result = get(self.name).infer(paths, query.text, declared_aerial=scene.source == AERIAL_SOURCE)
            items = result.pop("evidence")
            evidence = [Evidence(kind="text", summary=item) for item in items if item["type"] != "bounding_box"]
            if boxes := [item for item in items if item["type"] == "bounding_box"]:
                evidence.append(Evidence(kind="boxes", summary={"boxes": boxes}))
            return self._result(started, result, evidence=tuple(evidence)).model_copy(update={"checkpoint_sha": ADAPTER_SHA})
        except Exception as error:
            return self.error_result(error, started)
