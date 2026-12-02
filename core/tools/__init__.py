"""Production tool adapters. Importing this module loads no model weights."""

from core.tools.counting import CountingTool
from core.tools.flood_otsu import FloodOtsuTool
from core.tools.landcover import LandcoverTool
from core.tools.change import ChangeTool
from core.tools.grounding_dino import GroundingDINOTool
from core.tools.optical_sar import OpticalSARTool
from core.tools.qwen_vl import QwenVLTool

TOOLS = (CountingTool(), FloodOtsuTool(), LandcoverTool(), QwenVLTool(), GroundingDINOTool(), OpticalSARTool(), ChangeTool())

__all__ = ["CountingTool", "FloodOtsuTool", "LandcoverTool", "TOOLS", "QwenVLTool", "GroundingDINOTool", "OpticalSARTool", "ChangeTool"]
