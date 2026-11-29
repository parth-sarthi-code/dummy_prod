# FactIndic `dummy_prod` — Pipeline Summary & Walkthrough

`dummy_prod` is a compact, self-contained version of the **FactIndic Architecture v4 (Stages A–H)** multilingual factual summarization workbench. It preserves the **single local model pipeline blueprint** in code for inspection and explanation while executing live generation and claim verification over HTTPS API calls (`openai/gpt-oss-120b` via Groq) for sub-2-second responses.

---

## 1. End-to-End Architecture

```text
Source Text (en / hi / hi-en)
   │
   ▼
[Stage A] Source Ingestion          ──▶ Language & script detection + character-offset sentences
   │
   ▼
[Stage B–C] Extraction & Normalize  ──▶ SourceFact inventory (numbers, polarity, modality, speaker, salience)
   │
   ▼
[Stage D] Coverage Planning         ──▶ Partition facts into [MUST KEEP] vs [OPTIONAL] + length budget
   │
   ▼
[Stage E] Grounded Generation       ──▶ ApiSummarizerBackend (targeted checklist prompt)
   │                                    (LocalSingleModelPipeline kept in local_model.py as 1-model blueprint)
   ▼
[Stage F–G] Claim Verification      ──▶ Token overlap evidence retrieval + numeric/polarity check + API verify
   │
   ▼
[Stage H] Conservative Revision     ──▶ Drop contradicted claims + compute coverage ratios
   │
   ▼
FastAPI Response + Gruvbox Web UI   ──▶ Verified Final Summary, Claims, Source Facts, Coverage & JSON Audit
```

---

## 2. File-by-File Map

| File | Responsibility |
|---|---|
| [src/dummy_prod/pipeline.py](src/dummy_prod/pipeline.py) | `FactIndicPipeline` — orchestrates Stages A–H in one sequential `.run()` method. |
| [src/dummy_prod/local_model.py](src/dummy_prod/local_model.py) | `LocalSingleModelPipeline` — single local HuggingFace CausalLM (`LiquidAI/LFM3-1.7B`) + multilingual NLI (`MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`) blueprint. |
| [src/dummy_prod/api_backend.py](src/dummy_prod/api_backend.py) | `ApiSummarizerBackend` — runtime HTTPS summarizer (targeted checklist prompt) and JSON claim verifier (`openai/gpt-oss-120b`). |
| [src/dummy_prod/schemas.py](src/dummy_prod/schemas.py) | Pydantic v2 contracts (`SourceFact`, `CoveragePlan`, `ClaimCheck`, `VerificationReport`, `CoverageReport`, `FactIndicResult`). |
| [src/dummy_prod/app.py](src/dummy_prod/app.py) | FastAPI app exposing `/`, `/api/health`, `/api/examples`, `/api/summarize`. |
| [src/dummy_prod/web/](src/dummy_prod/web/index.html) | Minimal single-pipeline Gruvbox Dark web UI ([index.html](src/dummy_prod/web/index.html), [app.js](src/dummy_prod/web/app.js), [styles.css](src/dummy_prod/web/styles.css)). |
| [scripts/run_web.py](scripts/run_web.py) | Uvicorn entrypoint loading `.env` (`default --port 8001`). |
| [tests/test_dummy_prod.py](tests/test_dummy_prod.py) | Unit + FastAPI TestClient regression suite. |

---

## 3. Stage-by-Stage Walkthrough (`FactIndicPipeline.run`)

1. **Stage A — Source Ingestion (`detect_language_and_scripts`, `split_sentences_with_spans`)**
   - Detects `Devanagari` (`\u0900–\u097F`) and `Latin` (`A–Z/a–z`) scripts to classify the input as `en`, `hi`, or `hi-en` (Hinglish).
   - Splits text cleanly on English punctuation and Hindi danda (`।`) while preserving exact `[start_char, end_char]` spans.

2. **Stage B & C — Fact Inventory & Normalization (`_extract_and_normalize_facts`)**
   - Deduplicates sentences and extracts structured `SourceFact` entries:
     - **Numbers / units / percentages**: `₹11,000 crore`, `8%`, `2.5 गुना`, `62%`, etc.
     - **Polarity**: detects negation markers (`not`, `never`, `नहीं`, `nahi`).
     - **Modality**: flags hedged/proposed claims (`may`, `could`, `proposed`, `सकती`, `दावा`, `अनुसार`).
     - **Attribution**: detects speaker leads (e.g., `... said`, `... के अनुसार`).
     - **Salience**: prioritizes facts with quantitative data and lead positioning.

3. **Stage D — Coverage Planning (`_build_coverage_plan`)**
   - Ranks facts by salience and selects the top `fact_budget` items into `critical_facts` (`[MUST KEEP]`), placing remaining facts into `optional_facts` (`[OPTIONAL]`).
   - Enforces compression targets (`short`: `<=3` sentences / `~75` words, `concise`: `<=5` / `~115`, `detailed`: `<=8` / `~180`).

4. **Stage E — Grounded Generation (`api_backend.summarize` / `local_model.generate`)**
   - Formats the `[MUST KEEP]` and `[OPTIONAL]` checklist into `format_checklist_prompt()` alongside the source text (`TARGETED_SYSTEM_PROMPT`).
   - At runtime (`use_local_model=False`), `ApiSummarizerBackend` generates the summary in the exact input language/script while enforcing entity, numeric, modality, and attribution fidelity, normalizing non-breaking spaces/hyphens (`\u202f`, `\u2011`).
   - Setting `use_local_model=True` routes through `LocalSingleModelPipeline.generate()` (`LiquidAI/LFM3-1.7B`).

5. **Stage F & G — Claim Verification (`_verify_summary`)**
   - Splits the draft summary back into individual claims and matches top supporting `SourceFact` spans via token overlap.
   - Verifies each claim's numeric alignment (`numeric_ok`) and checks factual/polarity/modality consistency via `ApiSummarizerBackend.verify_claim()` (or `LocalSingleModelPipeline.score_nli()` when local mode is enabled).

6. **Stage H — Conservative Revision & Coverage (`_revise_conservatively`, `_compute_coverage`)**
   - Drops any claim marked `contradicted` from `final_summary`.
   - Computes `critical_fact_coverage`, `quantitative_preservation_rate`, `source_completeness_ratio`, and `important_omissions`.

---

## 4. Quick Setup

```bash
cp .env.example .env   # Add GROQ_API_KEY
PYTHONPATH=src /home/parth/.venv/bin/pytest -q
PYTHONPATH=src /home/parth/.venv/bin/python scripts/run_web.py --port 8001
```
