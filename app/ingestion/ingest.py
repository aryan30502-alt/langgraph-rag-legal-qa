"""Ingestion pipeline: load -> chunk -> upsert to real Pinecone.

Idempotent: chunk ids are deterministic (``<doc>::chunk-NNNN``), so re-running
overwrites the same vectors instead of creating duplicates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from app.config import Settings, get_settings
from app.ingestion.chunker import Chunk, chunk_documents
from app.ingestion.loader import load_documents
from app.retrieval.pinecone_store import PineconeStore


@dataclass
class IngestReport:
    documents: int
    chunks: int
    vectors_upserted: int
    namespace: str
    index_name: str
    embed_model: str

    def render(self) -> str:
        return (
            "Ingestion complete\n"
            "------------------\n"
            f"Documents:        {self.documents}\n"
            f"Chunks:           {self.chunks}\n"
            f"Vectors upserted: {self.vectors_upserted}\n"
            f"Index:            {self.index_name}\n"
            f"Namespace:        {self.namespace}\n"
            f"Embedding model:  {self.embed_model} (Pinecone integrated inference)\n"
        )


def _chunks_to_records(chunks: List[Chunk]) -> list[dict]:
    return [
        {
            "_id": c.chunk_id,
            "text": c.text,
            "source_file": c.source_file,
            "heading": c.heading,
            "chunk_index": c.chunk_index,
        }
        for c in chunks
    ]


def run_ingestion(settings: Settings | None = None) -> IngestReport:
    settings = settings or get_settings()
    settings.require_pinecone()

    docs = load_documents(settings.corpus_dir)
    chunks = chunk_documents(docs)

    store = PineconeStore(settings)
    store.ensure_index()
    upserted = store.upsert_chunks(_chunks_to_records(chunks))

    return IngestReport(
        documents=len(docs),
        chunks=len(chunks),
        vectors_upserted=upserted,
        namespace=settings.pinecone_namespace,
        index_name=settings.pinecone_index_name,
        embed_model=settings.pinecone_embed_model,
    )
