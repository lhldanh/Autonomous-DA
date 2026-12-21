# Hybrid retrieval (keyword + vector)

ADA-353/354/355. Plan §8: the Context Builder retrieves the top-K schema items and approved
memories. Default is keyword (BM25) only; `PIPELINE_RETRIEVAL_MODE=hybrid` adds a vector ranking
and fuses the two with reciprocal-rank fusion (RRF: `sum(w / (k + rank))`, k=60). Off by default,
so nothing changes unless you set it.

## Switches

| Setting | Default | Meaning |
|---|---|---|
| `PIPELINE_RETRIEVAL_MODE` | `keyword` | `hybrid` fuses BM25 and cosine rankings for schema and memory |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `EMBEDDING_API_KEY` | falls back to `LLM_API_KEY` | never logged |
| `EMBEDDING_BASE_URL` | falls back to `LLM_BASE_URL` | OpenAI-compatible endpoint |
| `EMBEDDING_DIM` | `1536` | must match the pgvector column |
| `EMBEDDING_BATCH_SIZE` | `96` | texts per API call |
| `VECTOR_STORE` | `memory` | `pgvector` stores vectors in `app.retrieval_vectors` |

## Package `dataworker/retrieval/`

- `Embedder` protocol; `OpenAIEmbedder` (batched, lazy `openai` import), `FakeEmbedder` (hashed
  tokens, deterministic, for tests).
- `VectorIndex` protocol, scoped by workspace and namespace; `InMemoryVectorIndex` and
  `PgVectorIndex`.
- `VectorRanker.sync` keeps an index equal to the documents the caller declares eligible (embeds
  new or changed text, deletes the rest); `rank` returns ids above `min_similarity` (0.2). An
  embedder or index failure degrades to keyword-only and is logged by exception type.
- `recall_at_k` / `compare_retrievers`: score any `(query, k) -> ids` retriever against labelled
  `(query -> relevant ids)` pairs, e.g. `compare_retrievers({"keyword": kw, "hybrid": hy}, labels)`.

## Where it plugs in

- **Memory** (`memory.retrieval.retrieve`, `MemoryManager(hybrid=...)`): only APPROVED, unexpired
  memories are handed to the index. Each retrieval syncs the workspace's index with that set, so a
  memory that is rejected, superseded, stale, expired or deleted is evicted, and queries are
  restricted to the same ids. A paraphrase with no lexical overlap can now be found; recency and hit
  boosts still apply on top of the fused score.
- **Schema** (`SchemaLinker(hybrid=...)`, `make_linker(..., hybrid=...)`): v1 fuses table and
  column rankings; v2 lets the fused table ranking fill seed slots left under `k_tables`, and never
  removes a keyword seed. Fused scores are rank based (about 0.016 at rank 1), not BM25 scores.
- `build_pipeline` builds the pieces from settings when the mode is `hybrid` (override with
  `retrieval=`). A `MemoryManager` or a linker that you pass in is only touched when it has no
  ranker yet.

## pgvector

Migration `0005` creates `app.retrieval_vectors` (`vector(1536)`, HNSW cosine index, primary key
`(workspace_id, namespace, item_id)`), only when the server offers the `vector` extension; on
plain Postgres it does nothing, so the rest of the schema is unaffected. Opt-in test, skipped
without `DW_TEST_PGVECTOR_URL`:

```bash
docker compose -p dwpgv -f infra/compose.pgvector.yaml up -d --wait
DW_TEST_PGVECTOR_URL=postgresql+psycopg://dataworker:dataworker@localhost:5544/dataworker uv run pytest tests/retrieval
docker compose -p dwpgv -f infra/compose.pgvector.yaml down -v
```
