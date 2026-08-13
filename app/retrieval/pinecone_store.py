"""Real Pinecone access using integrated inference (server-side embeddings).

We use ``create_index_for_model`` so Pinecone hosts the embedding model
(``llama-text-embed-v2``, 1024-dim, cosine). Ingestion upserts *text* records
via ``upsert_records`` and Pinecone embeds them; retrieval calls ``search`` with
raw query text. This removes the need for a separate embeddings API key.

Deterministic chunk ids mean re-ingestion performs safe upserts (overwrite),
not duplication. See docs/DECISIONS.md.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.config import Settings

# Fields we persist as record metadata (retrievable + citable).
RECORD_FIELDS = ["text", "source_file", "heading", "chunk_index"]


@dataclass
class RetrievedChunk:
    chunk_id: str
    source_file: str
    text: str
    heading: str
    score: float


class PineconeStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._pc = None
        self._index = None

    # -- lazy client construction so unit tests don't need real keys --
    @property
    def pc(self):
        if self._pc is None:
            self.settings.require_pinecone()
            from pinecone import Pinecone

            self._pc = Pinecone(api_key=self.settings.pinecone_api_key)
        return self._pc

    def ensure_index(self) -> None:
        """Create the integrated-inference index if it does not exist."""
        s = self.settings
        existing = {i["name"] for i in self.pc.list_indexes()}
        if s.pinecone_index_name not in existing:
            self.pc.create_index_for_model(
                name=s.pinecone_index_name,
                cloud=s.pinecone_cloud,
                region=s.pinecone_region,
                embed={
                    "model": s.pinecone_embed_model,
                    "field_map": {"text": "text"},
                },
            )
            # Wait until the index is ready.
            for _ in range(30):
                desc = self.pc.describe_index(s.pinecone_index_name)
                if desc.get("status", {}).get("ready"):
                    break
                time.sleep(2)

    @property
    def index(self):
        if self._index is None:
            self._index = self.pc.Index(self.settings.pinecone_index_name)
        return self._index

    def upsert_chunks(self, records: List[Dict[str, Any]], batch_size: int = 90) -> int:
        """Upsert text records. Pinecone embeds the ``text`` field server-side.

        Each record must contain ``_id`` plus the fields in RECORD_FIELDS.
        Returns the number of records upserted.
        """
        ns = self.settings.pinecone_namespace
        total = 0
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            self.index.upsert_records(ns, batch)
            total += len(batch)
        return total

    def query(self, question: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        """Search with raw text; Pinecone embeds the query server-side."""
        k = top_k or self.settings.top_k
        resp = self.index.search(
            namespace=self.settings.pinecone_namespace,
            query={"inputs": {"text": question}, "top_k": k},
            fields=RECORD_FIELDS,
        )
        return _parse_hits(resp)

    def stats(self) -> Dict[str, Any]:
        return self.index.describe_index_stats()


def _parse_hits(resp: Any) -> List[RetrievedChunk]:
    """Normalise the Pinecone search response into RetrievedChunk objects.

    The client returns an object like ``{"result": {"hits": [...]}}`` where each
    hit has ``_id``, ``_score`` and ``fields``. We access it defensively so the
    parser is easy to unit-test with plain dicts.
    """
    result = _get(resp, "result", {}) or {}
    hits = _get(result, "hits", []) or []
    out: List[RetrievedChunk] = []
    for hit in hits:
        fields = _get(hit, "fields", {}) or {}
        out.append(
            RetrievedChunk(
                chunk_id=str(_get(hit, "_id", "")),
                source_file=str(_get(fields, "source_file", "")),
                text=str(_get(fields, "text", "")),
                heading=str(_get(fields, "heading", "")),
                score=float(_get(hit, "_score", 0.0) or 0.0),
            )
        )
    return out


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Access a key on either a dict or an attribute-style object."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)
