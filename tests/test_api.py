"""API tests using FastAPI TestClient with the graph stubbed out.

We monkeypatch the compiled graph's invoke so no Pinecone/LLM keys are needed
and we can assert the HTTP contract (status codes, response shape, validation).
"""
from __future__ import annotations

from fastapi.testclient import TestClient

import app.main as main
from app.schemas import Citation


def _client():
    return TestClient(main.app)


def test_health_ok_and_does_not_call_llm():
    with _client() as c:
        r = c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "index" in body and "llm_model" in body


def test_ask_empty_question_returns_422():
    with _client() as c:
        r = c.post("/ask", json={"question": "   "})
    assert r.status_code == 422


def test_ask_missing_field_returns_422():
    with _client() as c:
        r = c.post("/ask", json={})
    assert r.status_code == 422


def test_ask_grounded_response_shape(monkeypatch):
    def fake_invoke(state):
        return {
            "answer": "The notice period is 60 days.",
            "grounded": True,
            "citations": [
                Citation(
                    source="02_employment_agreement_excerpt.md",
                    chunk_id="02_employment::chunk-0001",
                )
            ],
            "retrieved_chunks": [1, 2, 3],
            "accepted_chunks": [1, 2],
            "retrieval_status": "sufficient",
            "iterations": 1,
            "top_score": 0.83,
            "graph_path": ["retrieve", "quality_gate", "generate", "validate"],
        }

    monkeypatch.setattr(main._graph, "invoke", fake_invoke)
    with _client() as c:
        r = c.post("/ask", json={"question": "notice period?"})
    assert r.status_code == 200
    body = r.json()
    assert body["grounded"] is True
    assert body["citations"][0]["source"] == "02_employment_agreement_excerpt.md"
    assert body["trace"]["retrieval_status"] == "sufficient"
    assert body["trace"]["graph_path"][-1] == "validate"


def test_ask_unsupported_response_has_no_citations(monkeypatch):
    def fake_invoke(state):
        return {
            "answer": "I couldn't find that information in the provided documents.",
            "grounded": False,
            "citations": [],
            "retrieved_chunks": [1],
            "accepted_chunks": [],
            "retrieval_status": "insufficient",
            "iterations": 0,
            "top_score": 0.05,
            "graph_path": ["retrieve", "quality_gate", "cannot_answer"],
        }

    monkeypatch.setattr(main._graph, "invoke", fake_invoke)
    with _client() as c:
        r = c.post("/ask", json={"question": "capital of France?"})
    assert r.status_code == 200
    body = r.json()
    assert body["grounded"] is False
    assert body["citations"] == []
