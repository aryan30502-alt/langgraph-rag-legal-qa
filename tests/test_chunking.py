"""Unit tests for loading + chunking. No secrets required."""
from __future__ import annotations

from app.ingestion.chunker import chunk_document, chunk_documents
from app.ingestion.loader import Document, load_documents


def test_load_documents_reads_corpus_and_skips_readme():
    docs = load_documents("data/corpus")
    names = {d.source_file for d in docs}
    assert "01_matter_memo_arvind_v_northfield.md" in names
    assert "06_property_lease_clause.md" in names
    # README should not be treated as corpus content
    assert not any(d.source_file.lower().startswith("readme") for d in docs)
    assert len(docs) == 6


def test_chunk_ids_are_deterministic():
    doc = Document(source_file="02_employment_agreement_excerpt.md", text=_EMP)
    first = chunk_document(doc)
    second = chunk_document(doc)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    # id convention: <docstem>::chunk-NNNN
    assert first[0].chunk_id.startswith("02_employment_agreement_excerpt::chunk-")


def test_chunks_carry_metadata_and_split_by_section():
    doc = Document(source_file="02_employment_agreement_excerpt.md", text=_EMP)
    chunks = chunk_document(doc)
    headings = {c.heading for c in chunks}
    # section headings should be preserved as metadata
    assert "Notice period" in headings
    assert "Non-compete" in headings
    for c in chunks:
        assert c.source_file == "02_employment_agreement_excerpt.md"
        assert c.text.strip()
        assert c.chunk_index >= 0


def test_no_tiny_fragments():
    docs = load_documents("data/corpus")
    chunks = chunk_documents(docs)
    assert len(chunks) >= len(docs)  # at least one chunk per doc
    # after merging, no chunk should be an empty/near-empty fragment
    assert all(len(c.text.strip()) >= 20 for c in chunks)


_EMP = """# Employment agreement excerpt — Bluecrest Analytics (fiction)

**Employee:** Priya Nambiar
**Employer:** Bluecrest Analytics LLP

## Notice period

Either party may end this agreement by giving **60 days** written notice.

## Non-compete

For **12 months** after leaving, the employee may not work for a direct competitor.

## Confidentiality

Confidential information includes pricing sheets and unreleased roadmaps.
"""
