"""LLM client over an OpenAI-compatible endpoint (Groq by default).

The model is used ONLY to write a grounded answer from supplied context, or to
declare it cannot answer. It never invents citations — those are built
programmatically from retrieved Pinecone metadata (see graph/nodes.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List

from app.config import Settings

REFUSAL = "I couldn't find that information in the provided documents."

SYSTEM_PROMPT = (
    "You are a careful legal-document assistant. You answer questions ONLY using "
    "the supplied numbered document passages.\n"
    "Rules:\n"
    "1. Use only the provided passages. Do not use outside knowledge.\n"
    "2. Do not invent facts, names, numbers, dates, or citations.\n"
    "3. If the passages do not contain the answer, set can_answer to false.\n"
    "4. Keep the answer concise and factual.\n"
    "5. In used_sources, list the passage numbers you actually relied on to write "
    "the answer (e.g. [1, 3]). Do not list passages you did not use.\n"
    "Respond ONLY as strict JSON with this shape:\n"
    '{"can_answer": true|false, "answer": "...", "used_sources": [numbers]}\n'
    "If can_answer is false, set answer to an empty string and used_sources to []."
)


@dataclass
class LLMResult:
    can_answer: bool
    answer: str
    # 1-based passage numbers the model says it used; citations are still built
    # programmatically and only ever from real accepted chunks (see graph/nodes.py).
    used_sources: List[int] = field(default_factory=list)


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
        # Number the passages so the model can report which ones it used.
        numbered = [f"[{i}] {b}" for i, b in enumerate(context_blocks, start=1)]
        context = "\n\n---\n\n".join(numbered)
        user = (
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION: {question}\n\n"
            "Answer using only the context above. In used_sources, list the passage "
            "numbers you actually used."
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
    used = _coerce_int_list(data.get("used_sources", []))
    if not can or not answer:
        return LLMResult(can_answer=False, answer="")
    return LLMResult(can_answer=True, answer=answer, used_sources=used)


def _coerce_int_list(value: object) -> List[int]:
    """Best-effort parse of used_sources into a list of ints; ignore junk."""
    if not isinstance(value, list):
        return []
    out: List[int] = []
    for item in value:
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            continue
    return out
