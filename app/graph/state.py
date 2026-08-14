"""Typed LangGraph state."""
from __future__ import annotations

from typing import List, TypedDict

from app.retrieval.pinecone_store import RetrievedChunk
from app.schemas import Citation


class GraphState(TypedDict, total=False):
    # input
    question: str

    # retrieval
    retrieved_chunks: List[RetrievedChunk]
    retrieval_scores: List[float]
    accepted_chunks: List[RetrievedChunk]
    retrieval_sufficient: bool
    retrieval_status: str  # "sufficient" | "insufficient"
    top_score: float

    # generation
    answer: str
    grounded: bool
    citations: List[Citation]
    used_indices: List[int]  # 0-based positions into accepted_chunks the LLM used

    # control
    iterations: int
    graph_path: List[str]
