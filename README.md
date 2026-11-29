# FactIndic `dummy_prod`

Compact, easy-to-explain reference implementation of the **FactIndic A–H** multilingual factual summarization pipeline.

## Pipeline Stages (`src/dummy_prod/pipeline.py`)

```text
Source Text
  ├── Stage A: Ingestion          (detect language/scripts + sentence offsets)
  ├── Stage B–C: Fact Inventory   (extract numbers, polarity, modality, speaker, salience)
  ├── Stage D: Coverage Planning  (partition MUST KEEP vs OPTIONAL checklist)
  ├── Stage E: Generation         (API-backed targeted summarization; LocalSingleModelPipeline kept as single-model reference)
  ├── Stage F–G: Verification     (claim alignment + numeric/polarity check + API verification)
  └── Stage H: Revision           (drop contradicted claims & compute coverage metrics)
```

## Key Files

- [PIPELINE_SUMMARY.md](PIPELINE_SUMMARY.md) — Detailed walkthrough of Stages A–H and architecture.
- [src/dummy_prod/pipeline.py](src/dummy_prod/pipeline.py) — Single-class A–H orchestrator (`FactIndicPipeline`).
- [src/dummy_prod/local_model.py](src/dummy_prod/local_model.py) — Single local HuggingFace + NLI blueprint (`LocalSingleModelPipeline` with `LiquidAI/LFM3-1.7B` & `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`).
- [src/dummy_prod/api_backend.py](src/dummy_prod/api_backend.py) — HTTPS API backend executing live targeted-checklist summarization & claim verification.
- [src/dummy_prod/app.py](src/dummy_prod/app.py) — FastAPI endpoints (`/`, `/api/health`, `/api/examples`, `/api/summarize`).
- [src/dummy_prod/web/](src/dummy_prod/web/) — Minimal single-view Gruvbox web interface.

## Run

```bash
PYTHONPATH=src /home/parth/.venv/bin/python scripts/run_web.py --port 8001
```
