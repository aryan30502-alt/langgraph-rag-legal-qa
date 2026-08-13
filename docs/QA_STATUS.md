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

## Integration / live tests — PENDING user keys
NOT yet run in this environment (no Pinecone/Groq keys present). To be executed
by the user:
- [ ] `python -m scripts.ingest` → expect 6 docs / 16 chunks / 16 vectors upserted
- [ ] `/health` → 200
- [ ] `/ask` on ≥3 supported questions → grounded, correct citations
- [ ] `/ask` on ≥2 out-of-corpus questions → refusal, no citations
- [ ] `python -m eval.run_eval` → real pass/fail summary

## Citation integrity
Enforced structurally: citations are built from retrieved metadata in `validate`;
the LLM cannot emit citations. Unit tests confirm unsupported answers carry zero
citations and grounded answers cite only accepted (above-threshold) chunks.

## Secrets scan
`.env` is gitignored; `.env.example` holds dummy values only. No keys in code,
logs, or docs. (Full scan run at finalisation — see README / git.)

## Remaining issues
- `SCORE_THRESHOLD` uncalibrated vs real embedding scores (default 0.35).
- Live end-to-end run outstanding (needs free keys).
