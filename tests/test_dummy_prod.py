"""Tests for the compact dummy_prod FactIndic A-H pipeline and web API."""

from __future__ import annotations

from fastapi.testclient import TestClient

from dummy_prod.api_backend import ApiSummarizerBackend
from dummy_prod.app import create_app
from dummy_prod.pipeline import FactIndicPipeline
from dummy_prod.schemas import ClaimStatus, CoveragePlan, SourceFact


class _StubApiBackend(ApiSummarizerBackend):
    def __init__(self) -> None:
        super().__init__(api_key="stub-key")

    def summarize(self, source_text: str, plan: CoveragePlan, language_label: str) -> str:
        assert plan.critical_facts
        return "RBI raised the benchmark repo rate by 25 basis points to 5.50% in October 2026."

    def verify_claim(self, claim_text: str, evidence_facts: list[SourceFact]) -> tuple[ClaimStatus, str]:
        return ClaimStatus.SUPPORTED, "Claim matches entity and numeric facts."


def test_pipeline_stages_a_to_h():
    pipeline = FactIndicPipeline(api_backend=_StubApiBackend())
    src = (
        "The central bank raised its benchmark policy rate by 25 basis points to 5.50% in October 2026. "
        "Officials noted that higher borrowing costs could affect home loans."
    )
    res = pipeline.run(src, summary_length="concise", fact_budget=4)

    assert res.language.value == "en"
    assert len(res.source_facts) == 2
    assert res.coverage_plan.critical_facts
    assert "5.50%" in res.final_summary
    assert res.verification.status_counts["supported"] == 1
    assert res.coverage.quantitative_preservation_rate > 0
    assert res.stage_statuses["stage_e_generation"] == "api_backend"


def test_web_app_routes_and_ui():
    app = create_app(pipeline=FactIndicPipeline(api_backend=_StubApiBackend()))
    with TestClient(app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "Verified Final Summary" in r_html.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["model_id"] == "LiquidAI/LFM3-1.7B"

        r_ex = client.get("/api/examples")
        assert r_ex.status_code == 200
        assert len(r_ex.json()) >= 3

        r_sum = client.post(
            "/api/summarize",
            json={
                "source_text": "RBI kept the repo rate at 6.5% on Friday.",
                "summary_length": "short",
                "fact_budget": 4,
            },
        )
        assert r_sum.status_code == 200
        body = r_sum.json()
        assert body["result"]["final_summary"]
        assert body["result"]["verification"]["supported_rate"] == 1.0
