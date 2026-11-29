"""FastAPI server for the compact FactIndic dummy_prod workbench."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from dummy_prod.pipeline import FactIndicPipeline
from dummy_prod.schemas import SummarizeRequest, SummarizeResponse

PACKAGE_DIR = Path(__file__).resolve().parent
WEB_DIR = PACKAGE_DIR / "web"

EXAMPLES: list[dict[str, str]] = [
    {
        "document_id": "ex_en",
        "label": "English (Union Cabinet)",
        "source_text": (
            "The Union Cabinet has approved an ₹11,000 crore scheme to strengthen domestic "
            "manufacturing of construction and infrastructure equipment, including tunnel-boring "
            "machines, hydraulic excavators and ship-to-shore cranes. The programme will operate "
            "for eight years, beginning in 2026–27, with an initial two-year period for companies "
            "to establish manufacturing facilities. Eligible manufacturers and component producers "
            "will receive sales-linked incentives ranging from 8% to 13% over five years, alongside "
            "up to ₹375 crore in viability-gap funding for a dedicated testing facility. China "
            "introduced export restrictions on tunnel-boring machines effective November 18, 2026."
        ),
    },
    {
        "document_id": "ex_hi",
        "label": "Hindi (RBI GDP Report)",
        "source_text": (
            "आरबीआई की अक्टूबर 2026 की रिपोर्ट के अनुसार, पहली तिमाही में वास्तविक जीडीपी वृद्धि "
            "7.8 प्रतिशत दर्ज की गई। विनिर्माण और सेवा क्षेत्रों में मजबूत वृद्धि देखी गई, लेकिन "
            "कमजोर मानसून तथा ऊर्जा कीमतों में उतार-चढ़ाव भविष्य के लिए जोखिम पैदा कर सकते हैं।"
        ),
    },
    {
        "document_id": "ex_hinglish",
        "label": "Roman Hinglish (Gig Workers)",
        "source_text": (
            "Ek draft policy report ke mutabik, gig workers aur delivery partners ko health aur "
            "insurance benefits dene ka proposal rakha gaya hai, jo saal mein kam se kam 90 din "
            "kaam karte hain. Abhi iski eligibility final rules par depend karegi."
        ),
    },
]


def create_app(pipeline: FactIndicPipeline | None = None) -> FastAPI:
    app = FastAPI(title="FactIndic Workbench", version="0.1.0")
    runtime = pipeline or FactIndicPipeline()
    app.state.pipeline = runtime

    app.mount("/assets", StaticFiles(directory=str(WEB_DIR)), name="assets")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "pipeline_mode": "factindic_v4",
            "model_id": runtime.local_model.config.model_id,
            "nli_model_id": runtime.local_model.config.nli_model_id,
            "api_ready": runtime.api_backend.is_configured,
        }

    @app.get("/api/examples")
    def examples() -> list[dict[str, str]]:
        return EXAMPLES

    @app.post("/api/summarize", response_model=SummarizeResponse)
    def summarize(req: SummarizeRequest) -> SummarizeResponse:
        cleaned = req.source_text.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="source_text must not be empty.")
        try:
            result = runtime.run(
                cleaned,
                summary_length=req.summary_length,
                fact_budget=req.fact_budget,
                max_words=req.max_words,
            )
            return SummarizeResponse(
                source_text=cleaned,
                result=result,
                telemetry={
                    "run_id": result.run_id,
                    "latency_ms": result.latency_ms,
                    "model_id": runtime.local_model.config.model_id,
                },
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    return app


app = create_app()
