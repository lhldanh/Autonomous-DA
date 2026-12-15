# Text-to-SQL context: linking, semantic layer, few-shot, prompts

Everything the SQL-generation step needs to see, built offline and deterministically in
`dataworker/text2sql/` (no embeddings API, no network, no Spark).

```
question / sub-question
   |-- SchemaLinker.link()      -> SchemaSlice   (tables + columns + join keys, rendered as DDL)
   |-- semantic.resolve_metrics -> [MetricDef]   (governed definitions named in the question)
   |-- semantic.ambiguity       -> [Ambiguity]   (-> Understand/Clarify asks the user)
   |-- FewShotStore.select()    -> [FewShotExample]
   v
prompts.build_messages(question, slice, metrics, examples, error=None)  -> system + user messages
```

## Schema linking (`linking.py`)

- `CatalogDescriptions` (`data/olist_descriptions.json`) carries table/column descriptions, Spark
  types, value hints (`order_status`, `payment_type`), primary/foreign keys and "soft joins"
  (zip prefix to geolocation, category to translation). It records the dataset quirks:
  duplicate `review_id` rows (use `review_pk`), the `product_*_lenght` typos, the Portuguese to
  English category translation table (not every category has a row), and geolocation having
  many rows per zip prefix. A test checks the JSON against `infra/sql/01_olist_schema.sql`.
- `SchemaIndex` builds one BM25 document per table and per column from split identifiers
  (`order_purchase_timestamp` -> order purchase timestamp), type and description. Pass a
  `SchemaCatalog` to restrict it to what the connector actually exposes.
- Query side: stopword removal, light stemming, a synonym table (revenue -> price / payment value /
  freight value, late -> delivered customer date / estimated delivery date, a four-digit year ->
  purchase timestamp, ...).
- `link()`: rank tables (own score + best two column scores), keep the top `k_tables` (default 4)
  above 20% of the best score; add FK bridging tables when two picked tables are joinable only
  through others (at most 2 bridges, at most 2 intermediates per path); keep the top
  `k_columns` (default 12) scoring columns; ALWAYS keep primary and foreign key columns of every
  selected table (and soft-join columns when both sides are present). Each table has a score and a
  reason (matched terms, or "fk-bridge").
- `SchemaSlice.render()` gives DDL-like text with trimmed comments and a `-- Joins:` list.
  `merge_slices` unions per-sub-question slices.

## Semantic layer (`semantic.py`, `data/metrics.json`)

Metric definitions with name, aliases, SQL expression, tables/joins, filters, grain and pitfalls
(for example fan-out between `order_items` and `order_payments`): `gross_merchandise_value`,
`revenue_incl_freight`, `payment_value`, `orders_count`, `late_delivery_rate`,
`average_review_score`, `unique_customers`, `customer_accounts`, `delivery_time_days`,
`delivery_delay_days`, `shipping_time_days`.

- `resolve_metrics(question)`: definitions named explicitly (name or alias). Bare "revenue" does not resolve.
- `ambiguity(question)`: generic terms ("revenue", "sales", "delivery time", "number of customers")
  with all candidate definitions and a clarifying question. Suppressed when the question already
  pins one ("revenue including freight", "GMV"). The orchestrator's Clarify phase can use it.

## Few-shot (`fewshot.py`, `data/fewshot_olist.json`)

12 vetted Spark SQL examples, each with a `cluster` (window, dates, dedupe_fanout,
aggregate_join) and tags. Selection = BM25 over question + tags + tables, top-N, at most one
example per cluster, ties broken by id (deterministic). All examples are checked against the
schema with `validate_sql` in tests.

**No eval leakage rule.** Examples must differ in tables and shape from the gold tasks. A test
normalises SQL with sqlglot and fails if any example equals a gold `reference_sql` (runs when
`benchmarks/olist/tasks` exists). Equality is a floor, not a guarantee: reviewers should still
reject near-copies of a gold task.

## Prompts (`prompts.py`)

`PROMPT_VERSION` (`t2s-spark-v2`), a system prompt (Spark functions for dates, `try_divide`,
backtick quoting, casts, LIMIT, read-only, only listed tables/columns, tables named as the
connector registers them) and `build_user_prompt` (question, schema, metrics, examples,
optional previous-error context). Output contract: one fenced `sql` block plus a `Rationale:`
line; `parse_response` extracts both. Templates are filled in one pass and raise on any missing
placeholder. Golden files in `tests/text2sql/golden/` pin the exact text; after a deliberate
change bump `PROMPT_VERSION` and run `UPDATE_GOLDEN=1 uv run pytest tests/text2sql`.

## Measuring linking (`linking_eval.py`)

```bash
uv run python -m dataworker.text2sql.linking_eval --tasks benchmarks/olist/tasks
uv run python -m dataworker.text2sql.linking_eval --tasks tests/fixtures/linking_cases.json --k 2 4
```

Table and column recall/precision at K (`k_tables`), macro-averaged, on the final slice
(bridge tables count as selected; always-kept join keys count against column precision, so
column precision is low by design). Accepts `table.column` or bare column names. The unit tests
assert floors on `tests/fixtures/linking_cases.json` and, when present, on the gold tasks.

## Known limitations

- Lexical only: paraphrases without shared words or a synonym entry are missed; embeddings
  could be added behind `text.Retriever`.
- Synonyms and descriptions are Olist-specific; another dataset needs its own descriptions and
  metrics files (loaders take a path).
- Linking is tuned on a 14-question fixture plus the first gold set; floors guard regressions,
  they are not a generalisation estimate.
- Generic words (`state`, `date`) match several tables; the slice then includes some extra
  tables, which lowers precision.
- Few-shot SQL is validated statically (sqlglot + catalog), not executed on Spark in CI.
- Prompts assume Spark 3.5 (`try_divide`, `COUNT_IF`); older runtimes lack them.

## Schema retrieval v2

`make_linker("v2")` (`retrieval_v2.py`) is a drop-in, profile- and relationship-aware replacement for the
v1 linker with better precision at equal recall; v1 stays available via `make_linker("v1")`. Design,
v1 vs v2 numbers, tuning-bias notes and failure analysis: `docs/schema-retrieval-v2.md`.
