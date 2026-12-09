"""CHANGE-V2 Siamese U-Net (abs-difference fusion) as a two-scene optical change tool.

Routed only for SATQUERY_CHANGE=1, a second scene, and two optical scenes on one 10 m grid (core/gate.py).
Validated on OSCD non-India cities, urban change only (docs/gates/CHANGE-V2.md). The answer is computed from the
change map alone, so the wording of the question never changes it. Model, normalisation and prediction are the
CHANGE-V2 runner's own code (change.siamese, change.oscd_data); the checkpoint is the retrained model that reproduced
the gated result (results/change-v2-repro/).
"""
import base64
import hashlib
import io
import os
from pathlib import Path
import time

from core.registry import ToolNeeds
from core.schema import Evidence, ToolResult
from core.tools.base import BaseTool

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "local-models/change-v2"
CHECKPOINT_SHA256 = "83753d3eb922f87740c50a563b91ec0c91667f9da277facb758295528320917d"
GATE = "CHANGE-V2"
GATE_COMMITS = ("9b5b6ae4687883aa0b64cd3bbec83d7546a5ac2c", "c723e8813f2286e5e0be0b5c5c991ceb7906b2a8")  # gate, amendment 1
RESULTS_COMMIT = "8e86feecef2e3c7183f63f8438d2a23dbfca02a5"  # results: CHANGE-V2 PASS
REPRO_RESULTS_COMMIT = "9c3b062"  # results: reproduction rerun
REPRO_CODE_COMMIT = "729b2ad18be13a9e71c1451e580ac3aefa2721e3"  # runner that trained the checkpoint
CHANGED_PCT_THRESHOLD = 1.0  # "did the area change" is yes when more than this share of pixels is flagged
DOMAIN = "outside tested domain, unverified; change model validated on OSCD non-India cities (urban change)"
BANDS, UNITS, GSD_M = ("B02", "B03", "B04", "B08"), "reflectance_x1e4", 10
OVERLAY_MAX = 512


def enabled() -> bool:
    return os.environ.get("SATQUERY_CHANGE") == "1"


class ChangeV2Tool(BaseTool):
    name = "change_v2"
    version = "siamese-unet-oscd-v2"
    needs = ToolNeeds(sensors=("S2",), bands=BANDS)

    def __init__(self, directory=None):
        super().__init__()
        self.directory = Path(directory or os.environ.get("SATQUERY_CHANGE_DIR") or DEFAULT_DIR)
        self._loaded = {}

    def _load(self, mode="s2"):
        """(model, norm, threshold). Fails closed unless the file matches its pinned SHA-256."""
        if "model" not in self._loaded:
            import torch
            from change import siamese
            data = (self.directory / "change-v2.pt").read_bytes()  # hash and load the same bytes
            if hashlib.sha256(data).hexdigest() != CHECKPOINT_SHA256:
                raise ValueError("Change checkpoint does not match its pinned SHA-256")
            ckpt = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
            if ckpt["model"] != "SiameseUNet" or not 0 < float(ckpt["threshold"]) < 1:
                raise ValueError("Change checkpoint identity/threshold mismatch")
            model = siamese.SiameseUNet()
            model.load_state_dict(ckpt["state_dict"], strict=True)
            model.eval()
            self._loaded["model"] = (model, ckpt["norm"], float(ckpt["threshold"]))
        return self._loaded["model"]

    def change_map(self, t1, t2):
        """Boolean (H, W) change map from two raw (4, H, W) arrays in B02 B03 B04 B08 digital numbers."""
        import numpy as np
        import torch
        from change import oscd_data as D, siamese
        model, norm, threshold = self._load()
        a, b = (D.normalise(np.asarray(x, np.float32), norm) for x in (t1, t2))
        return siamese.predict_city(model, a, b, torch.device("cpu")) > threshold

    def run(self, scene, query, pixels):
        started = time.perf_counter()
        try:
            import numpy as np
            from PIL import Image
            arrays = []
            for key in ("t1", "t2"):
                item = pixels[key]
                if tuple(item["bands"]) != BANDS or item["units"] != UNITS:
                    raise ValueError(f"{key} requires band order {BANDS} and units {UNITS}")
                x = np.asarray(item["pixels"])
                if x.ndim != 3 or x.shape[0] != 4 or not np.isfinite(x).all():
                    raise ValueError(f"{key} requires finite 4-band pixels")
                arrays.append(x)
            if arrays[0].shape != arrays[1].shape:
                raise ValueError("The two scenes are not on the same grid")
            changed = self.change_map(*arrays)
            pct = float(changed.mean() * 100)
            did = pct > CHANGED_PCT_THRESHOLD
            text = (f"{pct:.2f}% of the area changed between the two scenes. Did the area change? "
                    f"{'Yes' if did else 'No'} (yes when more than {CHANGED_PCT_THRESHOLD:g}% of pixels are flagged as changed). "
                    f"Domain: {DOMAIN}.")
            step = max(1, -(-max(changed.shape) // OVERLAY_MAX))
            rgba = np.zeros((*changed[::step, ::step].shape, 4), np.uint8)
            rgba[changed[::step, ::step]] = (230, 30, 30, 170)
            buffer = io.BytesIO()
            Image.fromarray(rgba, "RGBA").save(buffer, format="PNG")
            overlay = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
            record = {"tool": self.name, "gate": GATE, "gate_commits": list(GATE_COMMITS), "results_commit": RESULTS_COMMIT,
                      "repro_results_commit": REPRO_RESULTS_COMMIT, "repro_code_commit": REPRO_CODE_COMMIT,
                      "checkpoint_sha256": CHECKPOINT_SHA256, "scene_ids": [scene.scene_id, pixels.get("scene2_id")],
                      "changed_pct_threshold": CHANGED_PCT_THRESHOLD, "threshold_probability": self._load()[2],
                      "changed_pct": pct, "domain": DOMAIN}
            return self._result(started, {"answer": text, "percent_changed": pct, "changed": did, "domain": DOMAIN},
                                evidence=(Evidence(kind="mask", summary={
                                    "overlay_png": overlay, "overlay_step": step, "changed_pixels": int(changed.sum()),
                                    "shape": list(changed.shape), "domain": DOMAIN, "tool_status": "experimental_unvalidated",
                                    "change_v2": record}),))
        except Exception as error:
            return self.error_result(error, started)
