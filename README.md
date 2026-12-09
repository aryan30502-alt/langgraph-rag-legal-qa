# Legixo — Legal Q&A API

A small, grounded Q&A HTTP API over a corpus of fictional legal-style documents.
Ask a question → the system searches Pinecone, checks retrieval quality, and
either answers **with citations to the exact source chunks** or clearly says it
cannot find the answer in the documents. It never answers from general knowledge
and never fabricates citations.

Built with **Python + LangGraph + real Pinecone**. Runs at **₹0 / $0**: Pinecone
Starter (free, no card) for the vector DB *and* embeddings, Groq free tier for the
LLM.

### Highlights
- **Citations can't be faked** — they are built programmatically in the `validate`
  node from the chunks actually retrieved, and narrowed to the passages the model
  reports using. The LLM never emits a source id, so a fabricated citation is
  structurally impossible.
- **Refuses instead of guessing** — out-of-corpus and adversarial questions return a
  refusal with zero citations (verified 3/3, including a question the LLM *knows* the
  answer to but the corpus does not contain).
- **Bounded LangGraph** — a real retrieval-quality *branch* plus a max-iteration cap;
  the flow always terminates and skips the LLM entirely when retrieval is poor.
- **Verified, not claimed** — 13 unit tests that need no API keys, plus a live
  evaluation harness: **15/15 passed, 100% citation integrity, 3/3 refusals**.

---

## 1. Overview
- Ingest 6 fictional legal docs → chunk → store in Pinecone (server-side
  embeddings).
- `POST /ask` runs a LangGraph flow: **retrieve → quality_gate → (generate →
  validate | cannot_answer)**, bounded so it can't loop forever.
- Answers are grounded; citations are built programmatically from retrieved
  metadata; unsupported questions are refused.

## 2. Architecture
```
Documents ──► loader ──► chunker ──► Pinecone (integrated embeddings, upsert)
                                                │
POST /ask ──► LangGraph:  retrieve ──► quality_gate ──(branch)──► generate ──► validate ──► response
                                            └────────── insufficient ────────► cannot_answer
```
Full node-by-node map: [`docs/langgraph.md`](docs/langgraph.md).

## 3. Stack
| Layer | Choice | Notes |
|------|--------|-------|
| Language | Python 3.10+ | tested on 3.11 |
| Workflow | LangGraph `StateGraph` | real branch + bounded loop |
| Vector DB | **Pinecone** (serverless, Starter) | real hosted service |
| Embeddings | Pinecone integrated `llama-text-embed-v2` | 1024-dim, cosine, server-side |
| LLM | Groq `llama-3.3-70b-versatile` | OpenAI-compatible; swappable |
| API | FastAPI + Uvicorn | `POST /ask`, `GET /health` |

## 4. Requirements
- Python 3.10+
- A free **Pinecone** account (Starter plan — no credit card): https://app.pinecone.io
- A free **Groq** API key (no credit card): https://console.groq.com/keys

## 5. Installation
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 6. Environment variables
Copy the template and fill in your two keys:
```bash
cp .env.example .env
```
Required:
```
PINECONE_API_KEY=pcsk_...        # from Pinecone console
LLM_API_KEY=gsk_...              # from Groq console
```
Everything else has sensible defaults (index name, namespace, region
`us-east-1`, embedding model, LLM model, thresholds). See
[`.env.example`](.env.example). To switch the LLM to Gemini or OpenAI, change
`LLM_BASE_URL` + `LLM_MODEL` only — no code changes.

## 7. Pinecone setup
You do **not** need to create the index by hand. On first ingest the app calls
`create_index_for_model` and provisions a serverless index with **integrated
inference** (`llama-text-embed-v2`, **1024 dimensions, cosine metric**) in AWS
`us-east-1` (the Starter region). Env vars needed: `PINECONE_API_KEY`,
`PINECONE_INDEX_NAME`, `PINECONE_NAMESPACE`, `PINECONE_CLOUD`, `PINECONE_REGION`,
`PINECONE_EMBED_MODEL` — all defaulted in `.env.example`.

## 8. Index dimension / metric
- **Dimension:** 1024 (fixed by `llama-text-embed-v2`)
- **Metric:** cosine
- Because embeddings are computed by Pinecone, the index dimension is guaranteed
  to match the model — nothing to configure or mismatch.

## 9. Ingestion
```bash
python -m scripts.ingest
```
Example output:
```
Ingestion complete
------------------
Documents:        6
Chunks:           16
Vectors upserted: 16
Index:            legixo-legal-qa
Namespace:        default
Embedding model:  llama-text-embed-v2 (Pinecone integrated inference)
```

## 10. Start the server
```bash
uvicorn app.main:app --port 8000
```

## 11. `/health`
```bash
curl http://127.0.0.1:8000/health
```
```json
{"status":"ok","index":"legixo-legal-qa","namespace":"default",
 "llm_model":"llama-3.3-70b-versatile","embed_model":"llama-text-embed-v2"}
```
`/health` never calls the LLM.

## 12. `/ask` example
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the notice period in the Bluecrest employment agreement?"}'
```

## 13. Good grounded answer (shape)
```json
{
  "answer": "Either party may end the agreement with 60 days' written notice.",
  "grounded": true,
  "citations": [
    {"source": "02_employment_agreement_excerpt.md",
     "chunk_id": "02_employment_agreement_excerpt::chunk-0001"}
  ],
  "trace": {
    "graph_path": ["retrieve", "quality_gate", "generate", "validate"],
    "retrieved_count": 5, "accepted_count": 2,
    "retrieval_status": "sufficient", "iterations": 1, "top_score": 0.83
  }
}
```
`trace` is operational metadata only — never chain-of-thought. Citations reflect
only the chunks the model reports using (`used_sources`), so an answer cites the
precise source clause rather than every retrieved chunk — while still only ever
citing chunks that were actually retrieved and accepted.

## 14. Unsupported question (refusal)
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the capital of France?"}'
```
```json
{
  "answer": "I couldn't find that information in the provided documents.",
  "grounded": false,
  "citations": [],
  "trace": {"graph_path": ["retrieve","quality_gate","cannot_answer"],
            "retrieved_count": 5, "accepted_count": 0,
            "retrieval_status": "insufficient", "iterations": 0, "top_score": 0.07}
}
```

## 15. LangGraph architecture
See [`docs/langgraph.md`](docs/langgraph.md) for the node list, the branch, and
the execution bound.

## 16. Idempotent ingestion
Chunk ids are deterministic (`<doc-stem>::chunk-NNNN`). Re-running
`python -m scripts.ingest` **upserts (overwrites) the same vector ids** — no
duplicates. If the corpus is unchanged, the index ends in the same state. To wipe
and start fresh instead, delete the namespace/index from the Pinecone console (or
change `PINECONE_NAMESPACE`) before re-ingesting.

## 17. Testing
Unit tests need **no API keys** (Pinecone + LLM are injected as fakes):
```bash
pytest
```
Covers chunking (deterministic ids, section metadata), the graph (sufficient /
insufficient / bounded-loop paths), and the API contract (422 validation, grounded
+ refusal shapes).

## 18. Evaluation
Real evaluation against the live server (start the server + ingest first):
```bash
python -m eval.run_eval
```
Loads [`eval/self_test.json`](eval/self_test.json) (15 cases: direct, paraphrase,
multi-fact, out-of-corpus, adversarial), calls `/ask`, and prints real
pass/fail + source-hit + citation-integrity + unsupported-refusal metrics.

## 19. Engineering decisions
Summarised in [`docs/DECISIONS.md`](docs/DECISIONS.md): section-aware chunking,
Pinecone integrated embeddings, deterministic gate threshold, programmatic
citation architecture, refusal behaviour, deterministic ids, evaluation design.

## 20. Limitations
- `SCORE_THRESHOLD` is set to `0.25`, calibrated against live `llama-text-embed-v2`
  cosine scores on this corpus (relevant fact chunks land ~0.28–0.55). The gate is
  a cheap recall-oriented pre-filter; the LLM grounding step is the final arbiter
  and refuses when accepted chunks do not actually contain the answer.
- Free tiers have rate limits (Groq ~30 req/min); fine for this workload, not
  production traffic.
- No reranking / hybrid search (intentionally out of scope — reliability first).
- The corpus is small; chunking is tuned for short heading-structured legal notes.

## 21. Video walkthrough
5–10 minute walkthrough: **https://looped.video/r/rec_3e2e162236902e5a691729dc**

Covers, in order:
1. The corpus and the goal — grounding and citation integrity.
2. Config and security — gitignored keys, Pinecone integrated embeddings.
3. Ingestion into real Pinecone, idempotent re-run, and the live vectors in the
   Pinecone console.
4. Starting the API and the `/health` check.
5. Grounded answers with exact-chunk citations, and the auditable `trace`.
6. Refusals on an out-of-corpus question and an adversarial one.
7. The LangGraph layout — the retrieval-quality branch and the bounded loop.
8. Unit tests (no keys) and the live evaluation harness (15/15).

---

© 2026 Aryan Sharma. All rights reserved. See [LICENSE](LICENSE).
