"""CLI entrypoint for corpus ingestion.

Usage:
    python -m scripts.ingest
"""
from __future__ import annotations

import sys

from app.ingestion.ingest import run_ingestion


def main() -> int:
    try:
        report = run_ingestion()
    except Exception as exc:  # surface a clean message, no stack noise
        print(f"[ingest] FAILED: {exc}", file=sys.stderr)
        return 1
    print(report.render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
