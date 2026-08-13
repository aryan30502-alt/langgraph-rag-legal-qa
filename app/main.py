"""FastAPI application exposing the Q&A API.

Endpoints:
    GET  /health  - liveness + config echo (never calls the LLM)
    POST /ask     - answer a question, grounded in the corpus, with citations
"""
from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.graph.graph import build_default_graph
from app.graph.state import GraphState
from app.schemas import AskRequest, AskResponse, Citation, HealthResponse, Trace

logger = logging.getLogger("legixo")

app = FastAPI(title="Legixo Legal Q&A API", version="1.0.0")

# Compile the graph once at import time; clients inside are lazy, so this does
# not require secrets until a request actually hits Pinecone / the LLM.
_settings = get_settings()
_graph = build_default_graph(_settings)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        index=_settings.pinecone_index_name,
        namespace=_settings.pinecone_namespace,
        llm_model=_settings.llm_model,
        embed_model=_settings.pinecone_embed_model,
    )


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be empty.")

    initial: GraphState = {"question": question, "graph_path": []}
    try:
        final: GraphState = _graph.invoke(initial)
    except RuntimeError as exc:
        # Configuration problems (missing keys) — safe, explicit message.
        logger.error("Configuration error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:  # upstream (Pinecone/LLM) failure
        logger.exception("Upstream failure while answering")
        raise HTTPException(
            status_code=502, detail="Upstream service error while answering."
        ) from exc

    citations = [
        c if isinstance(c, Citation) else Citation(**c)
        for c in final.get("citations", [])
    ]
    trace = Trace(
        graph_path=final.get("graph_path", []),
        retrieved_count=len(final.get("retrieved_chunks", [])),
        accepted_count=len(final.get("accepted_chunks", [])),
        retrieval_status=final.get("retrieval_status", "insufficient"),
        iterations=final.get("iterations", 0),
        top_score=round(final.get("top_score", 0.0), 4),
    )
    return AskResponse(
        answer=final.get("answer", ""),
        grounded=bool(final.get("grounded", False)),
        citations=citations,
        trace=trace,
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):  # pragma: no cover
    logger.exception("Unhandled error")
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
