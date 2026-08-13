"""Section-aware markdown chunking with deterministic chunk ids.

Legal notes in this corpus are short and organised by markdown headings
(``#`` title, ``##`` sections). We chunk on heading boundaries so each chunk
maps to a meaningful legal section (notice period, non-compete, interest, ...),
which makes citations precise. Oversized sections are split by paragraph with
a small overlap; tiny trailing sections are merged into the previous chunk so
we never emit useless fragments.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from app.ingestion.loader import Document

# Character budgets (these documents are small; keep whole sections together).
MAX_CHARS = 900
MIN_CHARS = 80
OVERLAP_CHARS = 120


@dataclass
class Chunk:
    chunk_id: str
    source_file: str
    text: str
    heading: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)


def _doc_id(source_file: str) -> str:
    return Path(source_file).stem


def _split_into_sections(text: str) -> List[tuple[str, str]]:
    """Return (heading, body) pairs.

    Everything before the first ``##`` (usually the ``#`` title + intro) becomes
    one section. Each ``##`` starts a new section.
    """
    lines = text.splitlines()
    sections: List[tuple[str, str]] = []
    current_heading = "Overview"
    current_lines: List[str] = []
    seen_h2 = False

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_heading, body))

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## "):
            if seen_h2 or current_lines:
                flush()
            current_heading = stripped.lstrip("#").strip()
            current_lines = []
            seen_h2 = True
        elif stripped.startswith("# ") and not seen_h2:
            # H1 title: use as the heading of the overview section.
            current_heading = stripped.lstrip("#").strip()
            current_lines.append(stripped.lstrip("#").strip())
        else:
            current_lines.append(line)
    flush()
    return sections or [("Overview", text.strip())]


def _split_oversized(body: str) -> List[str]:
    """Split a too-long section on paragraph boundaries with overlap."""
    if len(body) <= MAX_CHARS:
        return [body]
    paras = [p.strip() for p in body.split("\n\n") if p.strip()]
    parts: List[str] = []
    buf = ""
    for para in paras:
        if buf and len(buf) + len(para) + 2 > MAX_CHARS:
            parts.append(buf.strip())
            buf = buf[-OVERLAP_CHARS:] + "\n\n" + para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf.strip():
        parts.append(buf.strip())
    return parts


def chunk_document(doc: Document) -> List[Chunk]:
    doc_id = _doc_id(doc.source_file)
    sections = _split_into_sections(doc.text)

    # Expand oversized sections; carry heading with each piece.
    pieces: List[tuple[str, str]] = []
    for heading, body in sections:
        for part in _split_oversized(body):
            pieces.append((heading, part))

    # Merge only tiny CONTINUATION fragments (same heading) produced by an
    # oversized-section split. Distinct headed sections are never merged, so
    # each legal section stays individually citable.
    merged: List[tuple[str, str]] = []
    for heading, part in pieces:
        if merged and len(part) < MIN_CHARS and merged[-1][0] == heading:
            prev_h, prev_t = merged[-1]
            merged[-1] = (prev_h, f"{prev_t}\n\n{part}")
        else:
            merged.append((heading, part))

    chunks: List[Chunk] = []
    for idx, (heading, text) in enumerate(merged):
        chunk_id = f"{doc_id}::chunk-{idx:04d}"
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                source_file=doc.source_file,
                text=text,
                heading=heading,
                chunk_index=idx,
            )
        )
    return chunks


def chunk_documents(docs: List[Document]) -> List[Chunk]:
    out: List[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc))
    return out
