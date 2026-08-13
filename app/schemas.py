"""Pydantic request/response models for the HTTP API."""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., description="Natural-language question about the corpus.")


class Citation(BaseModel):
    source: str = Field(..., description="Source file the answer chunk came from.")
    chunk_id: str = Field(..., description="Deterministic chunk id in Pinecone.")


class Trace(BaseModel):
    """Operational metadata only. Never contains chain-of-thought."""

    graph_path: List[str]
    retrieved_count: int
    accepted_count: int
    retrieval_status: str
    iterations: int
    top_score: Optional[float] = None


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    citations: List[Citation]
    trace: Trace


class HealthResponse(BaseModel):
    status: str
    index: str
    namespace: str
    llm_model: str
    embed_model: str
