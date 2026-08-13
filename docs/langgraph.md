# LangGraph workflow

The `/ask` flow is a compiled `StateGraph` (`app/graph/graph.py`). State is a
typed `TypedDict` (`app/graph/state.py`). Nodes live in `app/graph/nodes.py` and
receive their dependencies (Pinecone store, LLM client) by injection.

```
                 START
                   │
                   ▼
               retrieve
                   │
                   ▼
             quality_gate
            ┌──────┴───────────────┐
     sufficient              insufficient
            │                       │
            ▼                       ▼
        generate               cannot_answer
            │                       │
            ▼                       ▼
        validate                   END
       ┌────┴─────────────┐
    done │  retry          │ refuse
       ▼   └──► generate   ▼
      END      (bounded)  cannot_answer ──► END
```

## Nodes

- **retrieve** — Embeds the question via Pinecone integrated inference and queries
  the index for `TOP_K` chunks. Stores `retrieved_chunks` + scores in state and
  initialises `iterations = 0`.
- **quality_gate** — Deterministic retrieval-quality check. Accepts chunks whose
  similarity score ≥ `SCORE_THRESHOLD`; retrieval is *sufficient* when at least
  `MIN_RESULTS` chunks are accepted **and** the top score clears the threshold.
  Sets `retrieval_sufficient`, `accepted_chunks`, `retrieval_status`, `top_score`.
- **generate** — Runs ONLY on the sufficient path. Sends the question plus the
  accepted chunk text to the LLM under a strict grounding system prompt. The LLM
  returns JSON `{can_answer, answer}`. Increments `iterations`.
- **validate** — Deterministic grounding + citation step. Builds citations
  **programmatically** from `accepted_chunks` (the LLM never supplies them) and
  confirms the answer is backed by ≥ 1 real retrieved chunk. Sets final
  `grounded` + `citations`.
- **cannot_answer** — Terminal refusal. Emits the fixed refusal string, `grounded
  = false`, and zero citations. Reached from insufficient retrieval or after the
  retry budget is exhausted.

## The branch

`quality_gate` uses a conditional edge (`route_after_quality_gate`):
`sufficient → generate`, `insufficient → cannot_answer`. This is a real branch —
on insufficient retrieval the LLM is **never called**, so the system cannot
answer from general knowledge.

## Bounded execution

`validate` uses a conditional edge (`route_after_validate`):
- `done` (grounded) → `END`
- `retry` (not grounded, `iterations < MAX_ITERATIONS`) → `generate`
- `refuse` (retry budget spent) → `cannot_answer`

`MAX_ITERATIONS` (default **2**) caps `generate` calls, so the graph can never
loop forever. LangGraph's own `recursion_limit` is a second safety net.
