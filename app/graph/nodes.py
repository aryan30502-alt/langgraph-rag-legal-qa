"""LangGraph node implementations.

Nodes are built by factories so their dependencies (Pinecone store, LLM client)
can be injected — the real ones in production, fakes in unit tests. No node
constructs a client itself.

Citation integrity: the LLM never supplies citations. Citations are built
programmatically in ``validate`` from the chunks actually retrieved and accepted
for THIS request.
"""
from __future__ import annotations

from typing import Callable, List

from app.config import Settings
from app.graph.state import GraphState
from app.llm.client import REFUSAL, LLMClient
from app.retrieval.pinecone_store import PineconeStore, RetrievedChunk
from app.schemas import Citation

NodeFn = Callable[[GraphState], dict]


def _append_path(state: GraphState, name: str) -> List[str]:
    return list(state.get("graph_path", [])) + [name]


def make_retrieve(store: PineconeStore, settings: Settings) -> NodeFn:
    def retrieve(state: GraphState) -> dict:
        question = state["question"]
        chunks = store.query(question, top_k=settings.top_k)
        return {
            "retrieved_chunks": chunks,
            "retrieval_scores": [c.score for c in chunks],
            "iterations": 0,
            "graph_path": _append_path(state, "retrieve"),
        }

    return retrieve


def make_quality_gate(settings: Settings) -> NodeFn:
    """Deterministic retrieval-quality gate.

    A result is accepted when its similarity score clears the threshold.
    Retrieval is 'sufficient' when at least ``min_results`` chunks are accepted
    and the best score clears the threshold.
    """

    def quality_gate(state: GraphState) -> dict:
        chunks: List[RetrievedChunk] = state.get("retrieved_chunks", [])
        accepted = [c for c in chunks if c.score >= settings.score_threshold]
        top_score = max((c.score for c in chunks), default=0.0)
        sufficient = len(accepted) >= settings.min_results and top_score >= settings.score_threshold
        return {
            "accepted_chunks": accepted,
            "retrieval_sufficient": sufficient,
            "retrieval_status": "sufficient" if sufficient else "insufficient",
            "top_score": top_score,
            "graph_path": _append_path(state, "quality_gate"),
        }

    return quality_gate


def make_generate(llm: LLMClient) -> NodeFn:
    def generate(state: GraphState) -> dict:
        question = state["question"]
        accepted: List[RetrievedChunk] = state.get("accepted_chunks", [])
        blocks = [
            f"[source_file: {c.source_file} | section: {c.heading}]\n{c.text}"
            for c in accepted
        ]
        result = llm.generate(question, blocks)
        # Map the model's 1-based passage numbers to 0-based positions in accepted,
        # dropping anything out of range. These only NARROW citations to the chunks
        # actually used; they can never introduce a chunk that wasn't accepted.
        used_indices = [n - 1 for n in result.used_sources if 1 <= n <= len(accepted)]
        return {
            "answer": result.answer if result.can_answer else "",
            # Tentative; validate() confirms grounding and attaches citations.
            "grounded": bool(result.can_answer and result.answer),
            "used_indices": used_indices,
            "iterations": state.get("iterations", 0) + 1,
            "graph_path": _append_path(state, "generate"),
        }

    return generate


def make_validate() -> NodeFn:
    """Deterministic citation + grounding validation.

    Builds citations from accepted chunks and verifies every citation
    corresponds to a chunk retrieved for this request. If the model produced an
    answer but grounding cannot be established, the answer is not trusted.
    """

    def validate(state: GraphState) -> dict:
        accepted: List[RetrievedChunk] = state.get("accepted_chunks", [])
        answered = bool(state.get("grounded") and state.get("answer"))

        # Prefer the chunks the LLM said it used, to keep citations precise. Fall
        # back to all accepted chunks if the model named none (or none were valid),
        # so a grounded answer never loses its citations. Either way every citation
        # is a real accepted chunk — the model cannot introduce a fabricated one.
        used = state.get("used_indices") or []
        cited_chunks = [accepted[i] for i in used if 0 <= i < len(accepted)]
        if not cited_chunks:
            cited_chunks = accepted

        # Programmatic citations from real retrieved metadata, de-duplicated.
        seen = set()
        citations: List[Citation] = []
        for c in cited_chunks:
            key = (c.source_file, c.chunk_id)
            if key in seen:
                continue
            seen.add(key)
            citations.append(Citation(source=c.source_file, chunk_id=c.chunk_id))

        # A grounded answer must have at least one real citation.
        grounded = answered and len(citations) > 0
        return {
            "grounded": grounded,
            "citations": citations if grounded else [],
            "graph_path": _append_path(state, "validate"),
        }

    return validate


def make_cannot_answer() -> NodeFn:
    def cannot_answer(state: GraphState) -> dict:
        return {
            "answer": REFUSAL,
            "grounded": False,
            "citations": [],
            "retrieval_status": state.get("retrieval_status", "insufficient"),
            "graph_path": _append_path(state, "cannot_answer"),
        }

    return cannot_answer


# --- routing helpers (used by conditional edges) ---


def route_after_quality_gate(state: GraphState) -> str:
    return "sufficient" if state.get("retrieval_sufficient") else "insufficient"


def make_route_after_validate(settings: Settings) -> Callable[[GraphState], str]:
    def route_after_validate(state: GraphState) -> str:
        if state.get("grounded"):
            return "done"
        # Bounded retry: try generation again up to max_iterations, else refuse.
        if state.get("iterations", 0) < settings.max_iterations:
            return "retry"
        return "refuse"

    return route_after_validate
