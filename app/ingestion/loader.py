"""Discover and read corpus documents, preserving source filenames."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt"}


@dataclass
class Document:
    source_file: str  # bare filename, used for citations
    text: str


def load_documents(corpus_dir: str) -> List[Document]:
    """Read every supported file in ``corpus_dir`` (non-recursive by design).

    README files are skipped — they describe the corpus, they are not part of it.
    """
    root = Path(corpus_dir)
    if not root.exists():
        raise FileNotFoundError(f"Corpus directory not found: {root.resolve()}")

    docs: List[Document] = []
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if path.stem.lower() == "readme":
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        docs.append(Document(source_file=path.name, text=text))
    return docs
