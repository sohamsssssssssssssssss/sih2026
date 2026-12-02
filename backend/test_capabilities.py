import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app


def test_capabilities_serves_committed_evidence():
    path = Path(__file__).resolve().parents[1] / "docs/evidence/capabilities.json"
    expected = json.loads(path.read_text())
    response = TestClient(app).get("/capabilities")
    assert response.status_code == 200
    assert response.json()["evidence"] == expected
    assert {"capabilities", "tools"} <= response.json().keys()
    assert len({row["name"] for row in expected}) == len(expected) == 10
    assert {row["status"] for row in expected} == {"live", "experimental", "off", "in-progress", "validated"}


def test_counting_evidence_stays_validated_when_runtime_unavailable(monkeypatch):
    from core.counting import COUNTING_TOOL
    from models.base import ModelReadiness
    from models.counting import CUDA_REQUIRED, CountingModel

    monkeypatch.setattr(CountingModel, "readiness", lambda _: ModelReadiness(False, "CUDA_UNAVAILABLE", CUDA_REQUIRED))
    body = TestClient(app).get("/capabilities").json()
    row = next(row for row in body["evidence"] if row["name"] == "Counting")
    assert row["status"] == "validated"
    assert row["commit"] == "13c4989ea350774558a3082385a5bbe8e83b269a"
    assert row["evidence_path"] == "results/counting/v2/REPORT.md"
    assert row["why"].startswith(
        "On 1,000 fresh DIOR test pairs, the counting adapter gets 73.5% exact against 31.8% for Grounding DINO "
        "and 50% for always-0, and passes the preregistered gate. Its main strength is recognising when a class "
        "is absent; on present objects it counts no better than base Qwen."
    )
    assert all(text in row["why"] for text in ("95.4%", "51.6%", "51.8%", "10%", "V1 failed"))
    capability = next(row for row in body["capabilities"] if row["capability"] == "counting")
    assert (capability["tool"], capability["available"], capability["reason"]) == (COUNTING_TOOL, False, CUDA_REQUIRED)
    tool = next(row for row in body["tools"] if row["name"] == COUNTING_TOOL)
    assert tool["status"] == "validated"
    assert tool["evidence_refs"] == [f"{row['commit']} results/counting/v2/scores.json"]
    index = Path(__file__).resolve().parents[1] / "docs/evidence/INDEX.md"
    assert row["why"] in index.read_text()
