# Implementation State

## Current Status
Code-complete AND live-verified end to end (2026-08-14). Unit tests 12/12 (no
secrets). Real Pinecone ingest, `/health`, `/ask`, and the evaluation harness all
run green against live Pinecone (integrated inference) + Groq. Eval: 15/15 passed,
source-hit 100% (12/12), citation-integrity 100% (15/15), unsupported-refusal 3/3.

Two issues surfaced and fixed during the live run:
1. `pinecone==5.4.2` lacked integrated inference (`create_index_for_model` /
   `upsert_records` / text `search`). Pinned to `pinecone==7.3.0`; the deprecated
   `pinecone-plugin-inference` must not be installed alongside it.
2. `SCORE_THRESHOLD=0.35` was uncalibrated and wrongly refused the notice-period
   question (its answer chunk scores ~0.30). Recalibrated to `0.25`; relevant
   fact chunks land ~0.28–0.55, and the LLM grounding step still refuses
   unsupported queries that pass the gate.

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
- Over-citation: because citations are built from ALL accepted chunks, a few
  answers cite sibling chunks from the same document that the answer did not
  strictly use (e.g. #1, #12). Every citation is a REAL retrieved+accepted chunk
  (never fabricated); tightening to only the chunks the LLM used is optional polish.
- Free tiers rate-limit (Groq ~30 req/min) — fine for this workload.

## Last Verified
- 2026-08-14 (LIVE): ingest → 6 docs / 16 chunks / 16 vectors; index stats confirm
  16 vectors in namespace `default`. `/health` 200. `/ask` grounded+cited on
  supported Qs, refused on out-of-corpus + adversarial. `eval.run_eval` → 15/15.
- 2026-08-14: `pytest` → 12 passed after recalibration.

## Next Action
Record the 5–10 min video (install → ingest → start API → curl a few grounded
answers with citations → one refusal → LangGraph tour), add the link to README §21,
push to GitHub, submit the repo link.

## Commands
See CLAUDE.md "Key commands" and README.

## Important Files
- `app/graph/graph.py`, `app/graph/nodes.py` — the LangGraph workflow
- `app/retrieval/pinecone_store.py` — real Pinecone integrated inference
- `app/ingestion/chunker.py` — section-aware chunking
- `app/main.py` — FastAPI `/ask` + `/health`
- `eval/self_test.json`, `eval/run_eval.py` — gold set + real evaluation
