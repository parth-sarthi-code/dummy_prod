"""API-backed summarization and verification engine used at runtime in dummy_prod."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import httpx

from dummy_prod.schemas import ClaimStatus, CoveragePlan, SourceFact

DEFAULT_API_MODEL = "openai/gpt-oss-120b"
API_URL = "https://api.groq.com/openai/v1/chat/completions"

TARGETED_SYSTEM_PROMPT = """You are a strictly grounded multilingual summarizer (English, Hindi Devanagari, Roman Hinglish, Devanagari Hinglish).
Summarize ONLY using the SOURCE TEXT and the TARGETED VERIFICATION CHECKLIST below.
Rules:
1. Keep output in the EXACT language and script of the input ({language_label}).
2. Preserve EVERY [MUST KEEP] fact, number, unit, percentage, date/period, polarity, hedged/reported modality (e.g., proposed/claimed/can), and attribution.
3. Do NOT exaggerate restrictions into bans or add claims outside the source text.
4. Target <= {max_sentences} clean sentences (~{max_words} words) using normal spaces and hyphens.
5. Output ONLY the summary text."""

VERIFIER_SYSTEM_PROMPT = """You are a strict multilingual factual claim verifier.
Compare CLAIM against EVIDENCE for entity, aspect, polarity, modality, numbers, dates, and speaker attribution.
Return ONLY valid JSON:
{
  "decision": "supported" | "partially_supported" | "contradicted" | "unsupported",
  "reason": "<brief 1 sentence reason>"
}"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def format_checklist_prompt(source_text: str, plan: CoveragePlan) -> str:
    """Format Stage D coverage plan into the targeted verification checklist prompt."""
    lines = ["TARGETED VERIFICATION CHECKLIST:"]
    idx = 1
    for tier, group in (("MUST KEEP", plan.critical_facts), ("OPTIONAL", plan.optional_facts)):
        for fact in group:
            meta = [f"polarity={fact.polarity}", f"modality={fact.modality}"]
            if fact.attribution:
                meta.append(f"speaker={fact.attribution}")
            if fact.numbers:
                meta.append(f"numbers={', '.join(fact.numbers)}")
            lines.append(f"{idx}. [{tier}] {fact.statement} ({'; '.join(meta)})")
            idx += 1
    lines.extend(["", "SOURCE TEXT:", source_text])
    return "\n".join(lines)


def _clean_unicode_typography(text: str) -> str:
    """Normalize narrow non-breaking spaces and hyphens into standard typography."""
    return text.replace("\u202f", " ").replace("\u2011", "-").strip()


class ApiSummarizerBackend:
    """Thin HTTPS client running actual Stage E summarization and Stage G verification."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        if not (api_key or os.getenv("GROQ_API_KEY")):
            try:
                from dotenv import load_dotenv

                load_dotenv()
            except ImportError:
                pass
        self.api_key = api_key or os.getenv("GROQ_API_KEY") or ""
        self.model = model or os.getenv("GROQ_MODEL") or DEFAULT_API_MODEL
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key.strip())

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_completion_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        if not self.is_configured:
            raise RuntimeError("GROQ_API_KEY is missing in .env or environment.")

        token_budget = max_completion_tokens
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(2):
                payload: dict[str, Any] = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": temperature,
                    "max_completion_tokens": token_budget,
                }
                if self.model.startswith("openai/gpt-oss"):
                    payload["reasoning_effort"] = "low"
                if json_mode:
                    payload["response_format"] = {"type": "json_object"}

                resp = client.post(API_URL, headers=headers, json=payload)
                if resp.status_code >= 400:
                    raise RuntimeError(f"API error ({resp.status_code}): {resp.text[:250]}")
                choice = (resp.json().get("choices") or [{}])[0]
                content = (choice.get("message") or {}).get("content") or ""
                if content.strip():
                    return _clean_unicode_typography(content)
                if attempt == 0 and choice.get("finish_reason") == "length":
                    token_budget = max(2048, token_budget * 3)
                    continue
                raise RuntimeError(
                    f"API returned empty content (finish_reason={choice.get('finish_reason')})."
                )
        raise RuntimeError("API call exhausted retries.")

    def summarize(self, source_text: str, plan: CoveragePlan, language_label: str) -> str:
        """Stage E: Generate summary via API using the targeted checklist prompt."""
        sys_prompt = TARGETED_SYSTEM_PROMPT.format(
            language_label=language_label,
            max_sentences=plan.max_sentences,
            max_words=plan.max_words,
        )
        usr_prompt = format_checklist_prompt(source_text, plan)
        return self.complete(
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            temperature=0.1,
            max_completion_tokens=max(1024, plan.max_words * 6),
        )

    def verify_claim(self, claim_text: str, evidence_facts: list[SourceFact]) -> tuple[ClaimStatus, str]:
        """Stage G: Verify one summary claim against matched source facts."""
        if not evidence_facts:
            return ClaimStatus.UNSUPPORTED, "No matching source evidence found."
        ev_block = "\n".join(f"[{i+1}] {f.statement}" for i, f in enumerate(evidence_facts))
        raw = self.complete(
            system_prompt=VERIFIER_SYSTEM_PROMPT,
            user_prompt=f"CLAIM: {claim_text}\n\nEVIDENCE:\n{ev_block}",
            temperature=0.0,
            max_completion_tokens=768,
            json_mode=True,
        )
        match = _JSON_RE.search(raw)
        try:
            parsed = json.loads(match.group(0) if match else raw)
        except Exception:
            return ClaimStatus.PARTIALLY_SUPPORTED, "Verified with JSON parse fallback."
        status_map = {
            "supported": ClaimStatus.SUPPORTED,
            "partially_supported": ClaimStatus.PARTIALLY_SUPPORTED,
            "contradicted": ClaimStatus.CONTRADICTED,
            "unsupported": ClaimStatus.UNSUPPORTED,
        }
        decision = status_map.get(str(parsed.get("decision", "")).lower().strip(), ClaimStatus.PARTIALLY_SUPPORTED)
        return decision, str(parsed.get("reason") or "Verified against source facts.").strip()
