# Engineering Decisions

Short rationale for the meaningful choices. WHY, not restating WHAT.

## Chunking — section-aware, deterministic
Legal notes are organised by markdown headings. We chunk on heading boundaries so
each chunk is a coherent legal section (Notice period, Non-compete, Interest…),
which makes citations precise and human-checkable. Oversized sections split by
paragraph with a small overlap; only tiny *same-heading* continuation fragments
merge — distinct sections never merge, preserving citation granularity. Chunk ids
are deterministic (`<doc-stem>::chunk-NNNN`). Result on the sample corpus: 6 docs
→ 16 chunks.

## Embeddings — Pinecone integrated inference (`llama-text-embed-v2`)
Pinecone hosts the embedding model and embeds server-side on upsert/query. This
removes a whole API key + client, keeps dimension/metric guaranteed-consistent
with the index (1024-dim, cosine), and is free on the Starter plan. Verified
zero-cost (no credit card) as of Aug 2026.

## LLM — Groq free tier via OpenAI-compatible client
`llama-3.3-70b-versatile` over `https://api.groq.com/openai/v1`. Strong
instruction-following + JSON mode for reliable grounding/refusal, genuinely free
(no card), and OpenAI-compatible so the client code is standard. `LLM_BASE_URL` +
`LLM_MODEL` make it a config swap to Gemini or OpenAI with no code change.

## Pinecone configuration
Serverless, AWS `us-east-1` (the only Starter region), cosine metric, single
namespace (`default`). Index auto-created via `create_index_for_model` on first
ingest.

## Retrieval threshold — deterministic gate, not "ask the LLM if good"
The quality gate is a deterministic score threshold (`SCORE_THRESHOLD`, `0.25`)
plus a minimum accepted-count (`MIN_RESULTS`). Deterministic gating is cheaper,
reproducible, and testable, and it is what stops obviously out-of-corpus questions:
if nothing clears the bar, the LLM is never invoked. The threshold was calibrated
against real `llama-text-embed-v2` cosine scores on this corpus (relevant chunks
land ~0.28–0.55); it is recall-oriented, with the LLM grounding step as the final
arbiter for anything marginal that clears the gate (see QA_STATUS.md).

## Citation architecture — programmatic, LLM is not trusted
Citations are constructed in the `validate` node from the chunks actually
retrieved and accepted for the request. The LLM only writes prose; it never emits
source filenames or chunk ids. This makes fake citations structurally impossible
and guarantees every citation maps to a real retrieved vector.

For precision, the model returns `used_sources` — the passage numbers it relied
on — and `validate` narrows citations to just those accepted chunks (falling back
to all accepted chunks if the model names none). This is purely a NARROWING step:
because it can only select from already-accepted chunks, the model still cannot
introduce a fabricated citation.

## Refusal behaviour
Two independent guards: (1) insufficient retrieval → refuse before calling the
LLM; (2) the LLM's own `can_answer=false`. Either yields the fixed refusal string,
`grounded=false`, and zero citations.

## Deterministic vector IDs → idempotent ingestion
Same chunk id every run means re-ingestion upserts (overwrites) the same vectors
rather than duplicating. Running ingest twice is safe and leaves the index in the
same state (assuming the corpus is unchanged).

## Evaluation design
`eval/self_test.json` is a 15-case gold set derived directly from the corpus
(direct, paraphrase, multi-fact, out-of-corpus, adversarial-plausible). The
sample `sample_test_cases.*` referenced in the brief were not present in the repo,
so the gold set is authored from the actual documents. `eval/run_eval.py` calls
the live `/ask` and computes real metrics (source hit, citation integrity,
unsupported refusal) — no fabricated numbers.

## Bounded execution
`MAX_ITERATIONS` (default 2) caps generation retries in the graph; LangGraph's
`recursion_limit` is a secondary guard. The system can never spin forever.
