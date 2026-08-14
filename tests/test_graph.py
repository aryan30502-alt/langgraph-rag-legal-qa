"""Graph tests with injected fakes — no Pinecone/LLM keys required.

Covers the three behaviours the assignment cares about:
  - sufficient retrieval -> grounded answer with programmatic citations
  - insufficient retrieval -> refusal, no citations
  - bounded execution -> retries are capped, then it refuses
"""
from __future__ import annotations

from app.config import Settings
from app.graph.graph import build_graph
from app.llm.client import REFUSAL, LLMResult
from app.retrieval.pinecone_store import RetrievedChunk


class FakeStore:
    def __init__(self, chunks):
        self._chunks = chunks

    def query(self, question, top_k=None):
        return self._chunks


class FakeLLM:
    def __init__(self, result, record=None):
        self._result = result
        self._record = record if record is not None else []

    def generate(self, question, blocks):
        self._record.append(blocks)
        return self._result


def _settings():
    return Settings(score_threshold=0.35, min_results=1, max_iterations=2, top_k=5)


def _chunk(cid, src, score, text="some legal text", heading="H"):
    return RetrievedChunk(chunk_id=cid, source_file=src, text=text, heading=heading, score=score)


def test_sufficient_path_produces_grounded_answer_with_real_citations():
    chunks = [
        _chunk("02_employment::chunk-0001", "02_employment_agreement_excerpt.md", 0.82),
        _chunk("02_employment::chunk-0002", "02_employment_agreement_excerpt.md", 0.40),
        _chunk("06_lease::chunk-0000", "06_property_lease_clause.md", 0.10),  # below threshold
    ]
    store = FakeStore(chunks)
    llm = FakeLLM(LLMResult(can_answer=True, answer="The notice period is 60 days."))
    graph = build_graph(store, llm, _settings())

    out = graph.invoke({"question": "notice period?", "graph_path": []})

    assert out["grounded"] is True
    assert out["answer"] == "The notice period is 60 days."
    sources = {c.source for c in out["citations"]}
    ids = {c.chunk_id for c in out["citations"]}
    # only the two above-threshold chunks are cited; the 0.10 chunk is excluded
    assert sources == {"02_employment_agreement_excerpt.md"}
    assert ids == {"02_employment::chunk-0001", "02_employment::chunk-0002"}
    assert out["graph_path"] == ["retrieve", "quality_gate", "generate", "validate"]
    assert out["retrieval_status"] == "sufficient"


def test_used_sources_narrows_citations_to_the_chunk_the_llm_used():
    # Three accepted (above-threshold) chunks from the same document.
    chunks = [
        _chunk("02::chunk-0000", "02_employment_agreement_excerpt.md", 0.50, heading="Header"),
        _chunk("02::chunk-0001", "02_employment_agreement_excerpt.md", 0.40, heading="Notice period"),
        _chunk("02::chunk-0002", "02_employment_agreement_excerpt.md", 0.36, heading="Non-compete"),
    ]
    store = FakeStore(chunks)
    # Model reports it used only passage [2] (the notice-period chunk).
    llm = FakeLLM(LLMResult(can_answer=True, answer="60 days.", used_sources=[2]))
    graph = build_graph(store, llm, _settings())

    out = graph.invoke({"question": "notice period?", "graph_path": []})

    assert out["grounded"] is True
    ids = {c.chunk_id for c in out["citations"]}
    # only the chunk the LLM used is cited — not the sibling header/non-compete chunks
    assert ids == {"02::chunk-0001"}


def test_insufficient_retrieval_refuses_without_citations():
    chunks = [_chunk("x::chunk-0000", "x.md", 0.05)]  # everything below threshold
    store = FakeStore(chunks)
    llm = FakeLLM(LLMResult(can_answer=True, answer="should not be used"))
    graph = build_graph(store, llm, _settings())

    out = graph.invoke({"question": "capital of France?", "graph_path": []})

    assert out["grounded"] is False
    assert out["citations"] == []
    assert out["answer"] == REFUSAL
    assert "cannot_answer" in out["graph_path"]
    assert "generate" not in out["graph_path"]  # LLM never called on bad retrieval


def test_bounded_execution_caps_retries_then_refuses():
    chunks = [_chunk("a::chunk-0000", "a.md", 0.90)]  # retrieval is good
    store = FakeStore(chunks)
    calls = []
    # LLM keeps failing to answer -> forces retries
    llm = FakeLLM(LLMResult(can_answer=False, answer=""), record=calls)
    graph = build_graph(store, llm, _settings())

    out = graph.invoke({"question": "unanswerable from context", "graph_path": []})

    assert out["grounded"] is False
    assert out["answer"] == REFUSAL
    # generate is bounded to max_iterations (2), never infinite
    assert len(calls) == 2
    assert out["graph_path"].count("generate") == 2
    assert out["graph_path"][-1] == "cannot_answer"
