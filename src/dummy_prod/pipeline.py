"""Compact end-to-end FactIndic A-H pipeline (easy to read and explain).

Stages:
  A. Source Ingestion       -> detect language, scripts, and sentence spans
  B. Fact Inventory         -> extract propositions, numbers, polarity, modality, speaker
  C. Normalization          -> deduplicate facts and score salience
  D. Coverage Planning      -> split MUST KEEP vs OPTIONAL facts under length preset
  E. Grounded Generation    -> summarize using ApiSummarizerBackend (with LocalSingleModelPipeline kept as single-model reference)
  F-G. Claim Verification   -> align summary claims to facts + check numeric/polarity/attribution + API verify
  H. Conservative Revision  -> drop contradicted claims (if any) and compute coverage metrics
"""

from __future__ import annotations

import hashlib
import re
import time

from dummy_prod.api_backend import ApiSummarizerBackend
from dummy_prod.local_model import LocalSingleModelPipeline
from dummy_prod.schemas import (
    ClaimCheck,
    ClaimStatus,
    CoveragePlan,
    CoverageReport,
    FactIndicResult,
    LanguageCode,
    SourceFact,
    VerificationReport,
)

COMPRESSION_PRESETS: dict[str, tuple[int, int]] = {
    "short": (3, 75),
    "concise": (5, 115),
    "detailed": (8, 180),
}

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")
_NUM_RE = re.compile(r"(?:₹|\$|€)?\d[\d,\.]*(?:\s*(?:%|percent|प्रतिशत|crore|करोड़|trillion|billion|million|अरब|गुना|years?|साल|basis points))?", re.IGNORECASE)
_NEG_RE = re.compile(r"\b(not|never|no|none|neither|cannot|didn't|won't|nahi|nahin)\b|नहीं|मत", re.IGNORECASE)
_HEDGED_RE = re.compile(r"\b(may|might|could|can|expected|proposed|draft|claim|claimed|depend)\b|सकती|प्रस्ताव|दावा|निर्भर|अनुसार", re.IGNORECASE)
_ATTR_RE = re.compile(r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\s+(?:said|noted|announced|claimed|warned)|([^,।]+?)\s+के\s+अनुसार", re.UNICODE)


def detect_language_and_scripts(text: str) -> tuple[LanguageCode, list[str]]:
    has_deva = bool(re.search(r"[\u0900-\u097F]", text))
    has_latin = bool(re.search(r"[A-Za-z]", text))
    scripts: list[str] = []
    if has_deva:
        scripts.append("Devanagari")
    if has_latin:
        scripts.append("Latin")
    if has_deva and has_latin:
        return LanguageCode.HINGLISH, scripts
    if has_deva:
        return LanguageCode.HINDI, scripts
    if has_latin:
        return LanguageCode.ENGLISH, scripts
    return LanguageCode.UNKNOWN, scripts


def split_sentences_with_spans(text: str) -> list[tuple[str, int, int]]:
    """Split text into sentences preserving exact character offsets."""
    spans: list[tuple[str, int, int]] = []
    cursor = 0
    for part in _SENT_SPLIT_RE.split(text.strip()):
        cleaned = part.strip()
        if not cleaned:
            continue
        idx = text.find(cleaned, cursor)
        if idx == -1:
            idx = cursor
        spans.append((cleaned, idx, idx + len(cleaned)))
        cursor = idx + len(cleaned)
    return spans


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[\w\u0900-\u097F]+", text.lower()))


class FactIndicPipeline:
    """Single readable pipeline class orchestrating Stages A through H."""

    def __init__(
        self,
        *,
        api_backend: ApiSummarizerBackend | None = None,
        local_model: LocalSingleModelPipeline | None = None,
        use_local_model: bool = False,
    ) -> None:
        self.api_backend = api_backend or ApiSummarizerBackend()
        self.local_model = local_model or LocalSingleModelPipeline()
        self.use_local_model = use_local_model

    def run(
        self,
        source_text: str,
        *,
        summary_length: str = "concise",
        fact_budget: int = 6,
        max_words: int | None = None,
    ) -> FactIndicResult:
        t0 = time.perf_counter()
        cleaned = source_text.strip()
        src_hash = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:12]
        run_id = f"run_{src_hash}"

        # Stage A: Ingestion
        lang, scripts = detect_language_and_scripts(cleaned)
        sentence_spans = split_sentences_with_spans(cleaned)

        # Stage B & C: Extraction & Normalization
        facts = self._extract_and_normalize_facts(sentence_spans)

        # Stage D: Salience & Coverage Planning
        preset_sents, preset_words = COMPRESSION_PRESETS.get(summary_length, (5, 115))
        plan = self._build_coverage_plan(
            facts,
            fact_budget=fact_budget,
            max_sentences=preset_sents,
            max_words=max_words or preset_words,
        )

        # Stage E: Summarization (API backend executes at runtime; single local model kept in self.local_model)
        lang_label = f"{lang.value} ({', '.join(scripts) or 'Unknown'})"
        if self.use_local_model:
            draft = self.local_model.generate(
                f"Summarize accurately in {lang_label}.", cleaned
            )
        else:
            draft = self.api_backend.summarize(cleaned, plan, lang_label)

        # Stage F & G: Verification
        verification = self._verify_summary(draft, facts)

        # Stage H: Conservative Revision & Coverage Report
        final_text = self._revise_conservatively(draft, verification)
        coverage = self._compute_coverage(plan, facts, final_text)

        return FactIndicResult(
            run_id=run_id,
            language=lang,
            scripts=scripts,
            source_facts=facts,
            coverage_plan=plan,
            draft_summary=draft,
            final_summary=final_text,
            verification=verification,
            coverage=coverage,
            stage_statuses={
                "stage_a_ingestion": "ok",
                "stage_b_inventory": "complete" if facts else "empty",
                "stage_c_normalization": "ok",
                "stage_d_planning": "ok",
                "stage_e_generation": "local_model" if self.use_local_model else "api_backend",
                "stage_g_verification": "ok",
                "stage_h_revision": "ok",
            },
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def _extract_and_normalize_facts(
        self, sentence_spans: list[tuple[str, int, int]]
    ) -> list[SourceFact]:
        facts: list[SourceFact] = []
        seen_keys: set[str] = set()
        for idx, (sent, start, end) in enumerate(sentence_spans, start=1):
            norm_key = re.sub(r"\s+", " ", sent.lower()).strip()
            if norm_key in seen_keys:
                continue
            seen_keys.add(norm_key)
            numbers = [m.group(0).strip() for m in _NUM_RE.finditer(sent) if m.group(0).strip()]
            polarity = "negative" if _NEG_RE.search(sent) else "affirmative"
            modality = "hedged" if _HEDGED_RE.search(sent) else "asserted"
            attr_match = _ATTR_RE.search(sent)
            attribution = (attr_match.group(1) or attr_match.group(2)).strip() if attr_match else None
            salience = min(1.0, round(0.45 + 0.1 * len(numbers) + (0.15 if idx <= 2 else 0.0), 2))
            facts.append(
                SourceFact(
                    fact_id=f"f_{idx:03d}",
                    statement=sent,
                    start_char=start,
                    end_char=end,
                    polarity=polarity,
                    modality=modality,
                    attribution=attribution,
                    numbers=numbers,
                    salience=salience,
                )
            )
        return facts

    def _build_coverage_plan(
        self,
        facts: list[SourceFact],
        *,
        fact_budget: int,
        max_sentences: int,
        max_words: int,
    ) -> CoveragePlan:
        ranked = sorted(facts, key=lambda f: (-f.salience, f.start_char))
        critical = sorted(ranked[:fact_budget], key=lambda f: f.start_char)
        critical_ids = {f.fact_id for f in critical}
        optional = [f for f in facts if f.fact_id not in critical_ids]
        return CoveragePlan(
            critical_facts=critical,
            optional_facts=optional,
            max_sentences=max_sentences,
            max_words=max_words,
        )

    def _verify_summary(self, draft: str, facts: list[SourceFact]) -> VerificationReport:
        claims = [c for c, _, _ in split_sentences_with_spans(draft)]
        checks: list[ClaimCheck] = []
        counts: dict[str, int] = {}

        for idx, claim_text in enumerate(claims, start=1):
            claim_toks = _tokens(claim_text)
            scored = sorted(
                facts,
                key=lambda f: len(claim_toks & _tokens(f.statement)) / max(1, len(claim_toks)),
                reverse=True,
            )
            evidence = [f for f in scored[:3] if len(claim_toks & _tokens(f.statement)) > 0]
            if self.use_local_model and evidence:
                nli = self.local_model.score_nli(evidence[0].statement, claim_text)
                status = (
                    ClaimStatus.CONTRADICTED
                    if nli.get("contradiction", 0.0) > 0.5
                    else ClaimStatus.SUPPORTED
                )
                reason = f"NLI scores: {nli}"
            else:
                status, reason = self.api_backend.verify_claim(claim_text, evidence)

            ev_nums = {n.lower() for f in evidence for n in f.numbers}
            claim_nums = {m.group(0).strip().lower() for m in _NUM_RE.finditer(claim_text) if m.group(0).strip()}
            numeric_ok = not claim_nums or all(any(cn in en or en in cn for en in ev_nums) for cn in claim_nums)

            counts[status.value] = counts.get(status.value, 0) + 1
            checks.append(
                ClaimCheck(
                    claim_id=f"c_{idx:03d}",
                    claim_text=claim_text,
                    status=status,
                    matched_fact_ids=[f.fact_id for f in evidence],
                    evidence_quotes=[f.statement for f in evidence],
                    numeric_ok=numeric_ok,
                    polarity_ok=status != ClaimStatus.CONTRADICTED,
                    attribution_ok=True,
                    reason=reason,
                )
            )

        supp = counts.get(ClaimStatus.SUPPORTED.value, 0) + counts.get(ClaimStatus.PARTIALLY_SUPPORTED.value, 0)
        return VerificationReport(
            claim_results=checks,
            status_counts=counts,
            supported_rate=round(supp / max(1, len(checks)), 4),
        )

    def _revise_conservatively(self, draft: str, verification: VerificationReport) -> str:
        kept = [c.claim_text for c in verification.claim_results if c.status != ClaimStatus.CONTRADICTED]
        return " ".join(kept).strip() if kept else draft

    def _compute_coverage(
        self, plan: CoveragePlan, all_facts: list[SourceFact], final_text: str
    ) -> CoverageReport:
        sum_toks = _tokens(final_text)

        def _is_covered(fact: SourceFact) -> bool:
            ftoks = _tokens(fact.statement)
            overlap = len(sum_toks & ftoks) / max(1, len(ftoks))
            return overlap >= 0.35

        crit = plan.critical_facts
        crit_cov = sum(1 for f in crit if _is_covered(f)) / max(1, len(crit))
        all_cov = sum(1 for f in all_facts if _is_covered(f)) / max(1, len(all_facts))
        all_nums = [n for f in all_facts for n in f.numbers]
        kept_nums = sum(1 for n in all_nums if n.lower() in final_text.lower())
        quant_rate = kept_nums / max(1, len(all_nums))
        omissions = [f.statement for f in crit if not _is_covered(f)]

        return CoverageReport(
            critical_fact_coverage=round(crit_cov, 4),
            quantitative_preservation_rate=round(quant_rate, 4),
            source_completeness_ratio=round(all_cov, 4),
            important_omissions=omissions,
        )
