"""Single local model pipeline blueprint (easy to inspect and explain).

This module mirrors the single-model FactIndic inference stack:
1. Summarization LLM (`LiquidAI/LFM3-1.7B`) for fact-constrained Stage E drafting.
2. Multilingual NLI cross-encoder (`MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`)
   for Stage G claim verification against retrieved source spans.

In `dummy_prod`, the live API server routes generation and claim verification
through `api_backend.py` by default for fast latency without loading local GPU weights,
while keeping this single-model pipeline intact in the codebase.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LocalModelConfig:
    model_id: str = "LiquidAI/LFM3-1.7B"
    nli_model_id: str = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
    dtype: str = "bfloat16"
    device: str = "auto"
    max_new_tokens: int = 384


class LocalSingleModelPipeline:
    """Reference single-model loader for local HuggingFace summarization + NLI."""

    def __init__(self, config: LocalModelConfig | None = None) -> None:
        self.config = config or LocalModelConfig()
        self._tokenizer: Any = None
        self._model: Any = None
        self._nli_tokenizer: Any = None
        self._nli_model: Any = None

    def load(self) -> None:
        """Lazily load tokenizer, CausalLM, and multilingual NLI verifier."""
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        torch_dtype = torch.bfloat16 if self.config.dtype == "bfloat16" else torch.float16
        self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.config.model_id,
            device_map=self.config.device,
            torch_dtype=torch_dtype,
        )
        self._model.eval()

        self._nli_tokenizer = AutoTokenizer.from_pretrained(self.config.nli_model_id)
        self._nli_model = AutoModelForSequenceClassification.from_pretrained(
            self.config.nli_model_id
        )
        self._nli_model.eval()

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a grounded draft summary with the local CausalLM."""
        if self._model is None:
            self.load()
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
            )
        new_tokens = out_ids[0, inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def score_nli(self, premise: str, hypothesis: str) -> dict[str, float]:
        """Compute entailment / neutral / contradiction probabilities via NLI."""
        if self._nli_model is None:
            self.load()
        import torch

        inputs = self._nli_tokenizer(premise, hypothesis, return_tensors="pt", truncation=True)
        with torch.no_grad():
            logits = self._nli_model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).tolist()
        id2label = self._nli_model.config.id2label
        return {id2label[i].lower(): round(float(probs[i]), 4) for i in range(len(probs))}
