# Implementation State

## Current Status
Code-complete. Unit tests pass locally (12/12, no secrets). Live path (real
Pinecone ingest + `/ask` + eval) NOT yet run here — requires the user's free
Pinecone + Groq keys. Build + unit-test path is VERIFIED; live path is PENDING
user keys.

## Assignment Requirements
- [x] Python 3.10+ (built/tested on 3.11.5)
- [x] LangGraph (`StateGraph`, real branch + bounded loop)
- [x] Real Pinecone (integrated inference; client code written)
- [x] Ingestion (`scripts/ingest.py`, `app/ingestion/`)
- [x] Chunking (section-aware, deterministic ids)
- [x] Embeddings (Pinecone integrated `llama-text-embed-v2`, 1024-dim)
- [x] Retrieval (`app/retrieval/pinecone_store.py`)
- [x] Retrieval quality branch (`quality_gate` conditional edge)
- [x] Bounded graph execution (`MAX_ITERATIONS=2`)
- [x] Answer generation (`app/llm/client.py`, strict grounding prompt)
- [x] Grounded citations (programmatic in `validate`)
- [x] FastAPI `/ask` (+ `/health`)
- [x] README
- [x] LangGraph documentation (`docs/langgraph.md`)
- [x] Self-test (`eval/self_test.json`, 15 cases; `eval/run_eval.py`)
- [ ] Video preparation (user to record)

## Architecture
loader → chunker → Pinecone integrated upsert (ingest).
`POST /ask` → LangGraph: retrieve → quality_gate —(branch)→ generate → validate
| cannot_answer. Citations built programmatically from retrieved metadata.

## Completed
- Full package: config, schemas, ingestion, retrieval, llm, graph, main.
- 12 unit tests (chunking / graph / api) green without any keys.
- Chunker verified on real corpus: 6 docs → 16 section-level chunks.
- Docs: CLAUDE.md, README.md, langgraph.md, DECISIONS.md, QA_STATUS.md.

## Currently Working
Finalising docs + git history. No code blockers.

## Known Issues
- `SCORE_THRESHOLD=0.35` is a reasonable default but UNCALIBRATED against real
  `llama-text-embed-v2` scores. Recommend confirming after first live ingest.
- Live integration (real Pinecone/Groq) not exercised in this environment (no
  keys). Logic is unit-tested with fakes.

## Last Verified
- 2026-08-13: `pytest` → 12 passed. Chunk preview → 16 chunks, correct headings.
- Dependencies install cleanly into `.venv` (exit 0).

## Next Action
User: create free Pinecone + Groq keys → `.env` → `python -m scripts.ingest` →
start server → `python -m eval.run_eval`. Then calibrate `SCORE_THRESHOLD` if any
supported case is wrongly refused.

## Commands
See CLAUDE.md "Key commands" and README.

## Important Files
- `app/graph/graph.py`, `app/graph/nodes.py` — the LangGraph workflow
- `app/retrieval/pinecone_store.py` — real Pinecone integrated inference
- `app/ingestion/chunker.py` — section-aware chunking
- `app/main.py` — FastAPI `/ask` + `/health`
- `eval/self_test.json`, `eval/run_eval.py` — gold set + real evaluation
