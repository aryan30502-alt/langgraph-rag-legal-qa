"""Real evaluation harness — calls the live /ask endpoint and scores results.

Prerequisites:
    1. Ingest the corpus:      python -m scripts.ingest
    2. Start the API server:   uvicorn app.main:app --port 8000
    3. Run this evaluation:    python -m eval.run_eval

Metrics are computed from real HTTP responses. Nothing is fabricated.

Scoring:
    Supported cases  (expected_sources non-empty):
        pass  = grounded is true AND >= 1 expected source appears in citations.
    Unsupported cases (expected_sources empty):
        pass  = grounded is false AND no citations returned.

    Citation integrity = fraction of responses obeying the contract
        (grounded => >=1 citation; not grounded => 0 citations).
    Unsupported refusal = unsupported cases correctly refused / total unsupported.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx

BASE_URL = os.environ.get("EVAL_BASE_URL", "http://127.0.0.1:8000")
SELF_TEST = Path(__file__).with_name("self_test.json")


def load_cases() -> list[dict]:
    data = json.loads(SELF_TEST.read_text(encoding="utf-8"))
    return data["cases"]


def ask(client: httpx.Client, question: str) -> dict:
    resp = client.post(f"{BASE_URL}/ask", json={"question": question}, timeout=60)
    resp.raise_for_status()
    return resp.json()


def evaluate() -> int:
    cases = load_cases()
    passed = 0
    source_hits = 0
    supported_total = 0
    unsupported_total = 0
    unsupported_refused = 0
    citation_ok = 0
    rows = []

    with httpx.Client() as client:
        try:
            client.get(f"{BASE_URL}/health", timeout=10).raise_for_status()
        except Exception as exc:
            print(f"ERROR: server not reachable at {BASE_URL} ({exc}).")
            print("Start it with:  uvicorn app.main:app --port 8000")
            return 2

        for case in cases:
            resp = ask(client, case["question"])
            grounded = bool(resp.get("grounded"))
            cites = resp.get("citations", [])
            cited_sources = {c["source"] for c in cites}
            expected = set(case["expected_sources"])
            supported = len(expected) > 0

            # citation contract
            contract_ok = (grounded and len(cites) > 0) or (not grounded and len(cites) == 0)
            citation_ok += int(contract_ok)

            if supported:
                supported_total += 1
                hit = grounded and len(expected & cited_sources) > 0
                source_hits += int(hit)
                ok = hit
            else:
                unsupported_total += 1
                refused = (not grounded) and len(cites) == 0
                unsupported_refused += int(refused)
                ok = refused

            passed += int(ok)
            rows.append(
                {
                    "id": case["id"],
                    "type": case["type"],
                    "ok": ok,
                    "grounded": grounded,
                    "cited": sorted(cited_sources),
                    "expected": sorted(expected),
                }
            )

    total = len(cases)
    print("\nLegal Q&A RAG Evaluation")
    print("---------------------")
    for r in rows:
        mark = "PASS" if r["ok"] else "FAIL"
        print(
            f"[{mark}] #{r['id']:<2} {r['type']:<22} "
            f"grounded={str(r['grounded']):<5} "
            f"cited={r['cited']} expected={r['expected']}"
        )
    src_pct = (source_hits / supported_total * 100) if supported_total else 0.0
    cite_pct = (citation_ok / total * 100) if total else 0.0
    print("---------------------")
    print(f"Total tests:          {total}")
    print(f"Passed:               {passed}")
    print(f"Failed:               {total - passed}")
    print(f"Source retrieval hit: {src_pct:.1f}%  ({source_hits}/{supported_total})")
    print(f"Citation integrity:   {cite_pct:.1f}%  ({citation_ok}/{total})")
    print(f"Unsupported refusal:  {unsupported_refused}/{unsupported_total}")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(evaluate())
