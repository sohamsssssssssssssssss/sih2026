"""Production tool adapters. Importing this module loads no model weights."""

from core.tools.counting import CountingTool
from core.tools.fusion_landcover import FusionLandcoverTool, enabled as fusion_enabled
from core.tools.change_v2 import ChangeV2Tool, enabled as change_v2_enabled
from core.tools.flood_otsu import FloodOtsuTool
from core.tools.landcover import LandcoverTool
from core.tools.change import ChangeTool
from core.grounding import GROUNDING_TOOL, grounding_tool
from core.tools.grounding_adapter import GroundingAdapterTool
from core.tools.grounding_dino import GroundingDINOTool
from core.tools.optical_sar import OpticalSARTool
from core.tools.qwen_vl import QwenVLTool

TOOLS = (CountingTool(), FloodOtsuTool(), LandcoverTool(), QwenVLTool(), GroundingAdapterTool() if grounding_tool() == GROUNDING_TOOL else GroundingDINOTool(), OpticalSARTool(), ChangeTool(),
         *((FusionLandcoverTool(),) if fusion_enabled() else ()),
         *((ChangeV2Tool(),) if change_v2_enabled() else ()))

__all__ = ["CountingTool", "FloodOtsuTool", "LandcoverTool", "TOOLS", "QwenVLTool", "GroundingDINOTool", "OpticalSARTool", "ChangeTool"]
