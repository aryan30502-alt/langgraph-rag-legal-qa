"""LLM client over an OpenAI-compatible endpoint (Groq by default).

The model is used ONLY to write a grounded answer from supplied context, or to
declare it cannot answer. It never invents citations — those are built
programmatically from retrieved Pinecone metadata (see graph/nodes.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List

from app.config import Settings

REFUSAL = "I couldn't find that information in the provided documents."

SYSTEM_PROMPT = (
    "You are a careful legal-document assistant. You answer questions ONLY using "
    "the supplied document context.\n"
    "Rules:\n"
    "1. Use only the provided context. Do not use outside knowledge.\n"
    "2. Do not invent facts, names, numbers, dates, or citations.\n"
    "3. If the context does not contain the answer, set can_answer to false.\n"
    "4. Keep the answer concise and factual.\n"
    "Respond ONLY as strict JSON with this shape:\n"
    '{"can_answer": true|false, "answer": "..."}\n'
    "If can_answer is false, set answer to an empty string."
)


@dataclass
class LLMResult:
    can_answer: bool
    answer: str


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self.settings.require_llm()
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
            )
        return self._client

    def generate(self, question: str, context_blocks: List[str]) -> LLMResult:
        context = "\n\n---\n\n".join(context_blocks)
        user = (
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION: {question}\n\n"
            "Answer using only the context above."
        )
        resp = self.client.chat.completions.create(
            model=self.settings.llm_model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
        )
        raw = resp.choices[0].message.content or ""
        return _parse_llm_json(raw)


def _parse_llm_json(raw: str) -> LLMResult:
    """Parse the model's JSON defensively; fail safe to a refusal."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return LLMResult(can_answer=False, answer="")
    can = bool(data.get("can_answer", False))
    answer = str(data.get("answer", "") or "").strip()
    if not can or not answer:
        return LLMResult(can_answer=False, answer="")
    return LLMResult(can_answer=True, answer=answer)
