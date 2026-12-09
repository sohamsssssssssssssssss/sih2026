"""FUSION-V1 late fusion (mean of S2-only and S1-only ResNet-18 logits) as coarse land-cover scores.

Routed only when the optical cloud gate fires on a co-located S1+S2 scene and SATQUERY_FUSION=1 (core/gate.py).
Validated on BigEarthNet (Europe) under SIMULATED opaque cloud only (docs/gates/FUSION-V1.md); on India scenes
the answer is labelled outside the tested domain. Preprocessing, cloud masks and the fusion rule are the FUSION-V1
runner's own code (ben.fusion, ben.landcover); nothing is reimplemented here.
"""
import hashlib
import io
import os
from pathlib import Path
import time

from core.registry import ToolNeeds
from core.schema import Evidence, ToolResult
from core.tools.base import BaseTool

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "local-models/fusion-v1"
CHECKPOINT_SHA256 = {
    "s1": "cb9b409de364587d3be5447cb1c45f3d131116f52d2186ac137e67356ee103fa",
    "s2": "d0bff3f3f67df7faec6638327e4ee8a36b4d8e6c1a6f473420d560d140550238",
}
GATE = "FUSION-V1"
GATE_COMMIT = "f2cf37557a5551e3a74904cfb435fa12aecdbede"  # FUSION-V1 gate, amendment 1 (pre-run)
RESULTS_COMMIT = "fcc0fb309e38056264b19689971bd67df9dac145"  # results: FUSION-V1 PASS
CODE_COMMIT = "c978178e59715985a788cb329a7b754e9bf23e83"  # runner that trained the checkpoints
DOMAIN = "outside tested domain, unverified"
VALIDATION = "fusion validated on BigEarthNet Europe, simulated cloud"
BANDS = {"s1": ("VV", "VH"), "s2": ("B02", "B03", "B04", "B08")}
UNITS = {"s1": "dB", "s2": "reflectance_x1e4"}
CLASSES = ("trees", "shrub_grass", "cropland", "built", "water")


def enabled() -> bool:
    return os.environ.get("SATQUERY_FUSION") == "1"


class FusionLandcoverTool(BaseTool):
    name = "fusion_landcover"
    version = "fusion-v1-late"
    needs = ToolNeeds(sensors=("S1", "S2"), bands=(*BANDS["s1"], *BANDS["s2"]))

    def __init__(self, directory=None):
        super().__init__()
        self.directory = Path(directory or os.environ.get("SATQUERY_FUSION_DIR") or DEFAULT_DIR)
        self._loaded = {}

    def _load(self, mode="s1s2"):
        """(models, stats, coarse members, digest). Fails closed unless both files match their pinned SHA-256."""
        if mode != "s1s2":
            raise ValueError("fusion_landcover requires joint S1+S2")
        if mode not in self._loaded:
            import torch
            from ben import landcover as lc
            from ben.transfer import coarse_members
            checkpoints = {}
            for key, pinned in CHECKPOINT_SHA256.items():
                data = (self.directory / f"{key}.pt").read_bytes()  # hash and load the same bytes
                if hashlib.sha256(data).hexdigest() != pinned:
                    raise ValueError(f"Fusion checkpoint {key}.pt does not match its pinned SHA-256")
                checkpoints[key] = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
            s1, s2 = checkpoints["s1"], checkpoints["s2"]
            if (s1["model"], s2["model"]) != ("s1", "s2") or s1["classes"] != s2["classes"] or len(s1["classes"]) != 19:
                raise ValueError("Fusion checkpoint identity/class contract mismatch")
            if s1["preprocess_stats"] != s2["preprocess_stats"]:
                raise ValueError("Fusion checkpoints disagree on preprocessing statistics")
            members, _ = coarse_members(s1["classes"])
            if any(name not in members for name in CLASSES):
                raise ValueError("Checkpoint lacks a coarse class")
            models = {}
            for key, channels in (("s1", 2), ("s2", 4)):
                models[key] = lc.build_model(channels, 19)
                models[key].load_state_dict(checkpoints[key]["state_dict"], strict=True)
                models[key].eval()
            digest = hashlib.sha256((CHECKPOINT_SHA256["s1"] + CHECKPOINT_SHA256["s2"]).encode()).hexdigest()
            self._loaded[mode] = (models, s1["preprocess_stats"], {c: members[c] for c in CLASSES}, digest)
        return self._loaded[mode]

    def run(self, scene, query, pixels):
        started = time.perf_counter()
        try:
            import numpy as np
            import torch
            from ben import fusion
            models, stats, members, digest = self._load("s1s2")
            arrays = {}
            for key in ("s1", "s2"):
                item = pixels[key]
                if tuple(item["bands"]) != BANDS[key] or item["units"] != UNITS[key]:
                    raise ValueError(f"{key} requires band order {BANDS[key]} and units {UNITS[key]}")
                x = np.asarray(item["pixels"])
                if x.shape != (len(BANDS[key]), 120, 120) or not np.isfinite(x).all():
                    raise ValueError(f"{key} requires finite CHW 120x120 pixels")
                arrays[key] = x[None].astype(np.float32)
            device, idx = torch.device("cpu"), np.array([0])
            with torch.inference_mode():
                logits = fusion.late(*(models[k](fusion.batch(arrays, stats, k, idx, None, device)) for k in ("s2", "s1")))
            if logits.shape != (1, 19) or not torch.isfinite(logits).all():
                raise ValueError("Model returned invalid BEN-19 logits")
            scores = {name: float(torch.sigmoid(logits[0, indices].max())) for name, indices in members.items()}
            cloud = scene.cloud_pct
            text = (f"Uncalibrated coarse land-cover presence scores from Sentinel-1 + Sentinel-2 late fusion "
                    f"(optical scene cloud {cloud:g}%). Domain: {DOMAIN}. {VALIDATION[0].upper()}{VALIDATION[1:]}.")
            fusion_record = {"tool": self.name, "gate": GATE, "gate_commit": GATE_COMMIT, "results_commit": RESULTS_COMMIT, "code_commit": CODE_COMMIT,
                             "s2_checkpoint_sha256": CHECKPOINT_SHA256["s2"], "s1_checkpoint_sha256": CHECKPOINT_SHA256["s1"],
                             # The app's S1+S2 scene is one co-located scene, so both sensors share its id.
                             "s2_scene_id": scene.scene_id, "s1_scene_id": scene.scene_id, "triggering_cloud_pct": cloud,
                             "domain": DOMAIN, "validation": VALIDATION}
            return self._result(started, {"answer": text, "mode": "s1s2", "scores": scores, "domain": DOMAIN, "validation": VALIDATION},
                                evidence=(Evidence(kind="text", summary={
                                    "mode": "s1s2", "classes": list(CLASSES), "domain": DOMAIN, "validation": VALIDATION,
                                    "score_kind": "sigmoid(max member logit of the mean S1/S2 logits), not area fraction or calibrated confidence",
                                    "tool_status": "experimental_unvalidated", "fusion": fusion_record}),))
        except Exception as error:
            return self.error_result(error, started)
