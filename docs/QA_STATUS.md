# QA Status

Real, measured status only. Nothing fabricated.

## Environment
- Python: 3.11.5 (Windows)
- Virtualenv: `.venv`, dependencies installed from `requirements.txt` (exit 0)
- Key deps: fastapi 0.115.6, langgraph 0.2.61, pinecone 5.4.2, openai 1.59.6,
  pydantic 2.10.4, pytest 8.3.4

## Unit tests (no secrets required)
Command: `pytest`
Result (2026-08-13): **12 passed**, 1 warning (LangGraph deprecation notice only).

Coverage:
- `test_chunking.py` (4) — corpus load + README skip, deterministic ids,
  section headings preserved, no tiny fragments. PASS.
- `test_graph.py` (3) — sufficient path grounds + real citations; insufficient
  path refuses with no citations and never calls the LLM; bounded execution caps
  retries at MAX_ITERATIONS then refuses. PASS.
- `test_api.py` (5) — `/health` no-LLM; empty + missing question → 422; grounded
  response shape; unsupported response has no citations. PASS.

## Chunking sanity (measured)
`load_documents` → 6 documents (README skipped).
`chunk_documents` → 16 chunks, each with a meaningful section heading; smallest
useful section preserved separately (e.g. "Subletting", "Next hearing").

## Integration / live tests — VERIFIED 2026-08-14 (real Pinecone + Groq)
- [x] `python -m scripts.ingest` → 6 docs / 16 chunks / 16 vectors upserted
- [x] `describe_index_stats` → total_vector_count=16, namespace `default` = 16
- [x] `/health` → 200
- [x] `/ask` on supported questions → grounded, correct citations (e.g. notice
      period → "60 days", rent/deposit → ₹45,000 / ₹1,35,000, non-compete → 12 months)
- [x] `/ask` on out-of-corpus ("capital of France") + adversarial ("GST rate",
      "Harbor Bean Roasters non-compete") → refused, zero citations
- [x] `python -m eval.run_eval` → **15/15 passed**; source-hit 100% (12/12);
      citation-integrity 100% (15/15); unsupported-refusal 3/3

## Fixes applied during live run
- `pinecone` 5.4.2 → 7.3.0 (integrated inference API); removed deprecated
  `pinecone-plugin-inference`.
- `SCORE_THRESHOLD` 0.35 → 0.25 (calibrated to real `llama-text-embed-v2` scores).

## Citation integrity
Enforced structurally: citations are built from retrieved metadata in `validate`;
the LLM cannot emit citations. Unit tests confirm unsupported answers carry zero
citations and grounded answers cite only accepted (above-threshold) chunks.

## Secrets scan
`.env` is gitignored; `.env.example` holds dummy values only. No keys in code,
logs, or docs. (Full scan run at finalisation — see README / git.)

## Remaining issues
- Minor over-citation on a few answers (cites sibling chunks from the correct
  document). All citations are real accepted chunks; not fabricated. Optional polish.
- Only outstanding submission task: record + link the walkthrough video.
