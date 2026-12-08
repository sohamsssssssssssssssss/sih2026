"""Ask adapter for the checksum-verified Counting V2 model."""
from time import perf_counter

from core.adapter_domain import AERIAL_SOURCE
from core.counting import COUNTING_TOOL
from core.registry import ToolNeeds
from core.schema import Evidence
from core.tools.base import BaseTool, materialize_paths
from models.counting import ADAPTER_SHA, CountingModel
from orchestrator.registry import get


class CountingTool(BaseTool):
    name = COUNTING_TOOL
    version = CountingModel.version
    needs = ToolNeeds(sensors=("S2", "RGB_HR", "S1S2", "UNKNOWN"))

    @property
    def unavailable_reason(self):
        return get(self.name).readiness().detail

    def run(self, scene, query, pixels):
        started = perf_counter()
        try:
            with materialize_paths(pixels, count=1) as paths:
                result = get(self.name).infer(paths, query.text, declared_aerial=scene.source == AERIAL_SOURCE)
            evidence = tuple(Evidence(kind="text", summary=item) for item in result.pop("evidence"))
            return self._result(started, result, evidence=evidence).model_copy(update={"checkpoint_sha": ADAPTER_SHA})
        except Exception as error:
            return self.error_result(error, started)
