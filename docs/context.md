# Context Builder and compaction (ADA-138, ADA-142)

`dataworker/context/` assembles a prompt from named sections under a hard token budget and
compacts tool results and history into small, citable records. It is self-contained: nothing in
the pipeline or the investigator imports it yet. `adapters.py` shows how the existing text2sql
objects plug in.

## Token estimation

`TokenCounter` is a protocol with one method, `count(text) -> int`. The default
`CharTokenCounter` is `ceil(ascii_chars / 3.5 + non_ascii_chars)`: conservative, dependency-free,
monotone. `tiktoken` is only a transitive dependency (through the optional `llm` extra), so it is
not used; pass any object with a `count` method to `ContextBuilder(counter=...)` for exact counts.

## Sections

Sections keep the order they are passed in (the table order below for the standard layout). Priority
only decides who gives up tokens first; consecutive sections with the same role share one message.

| Section | Role | Priority | Min | Max | Mandatory | Degradation |
|---|---|---|---|---|---|---|
| `system_rules` | system | 100 | 0 | 3000 | yes | none: overflow if over max |
| `objective` (+ clarified metrics) | user | 90 | 100 | 800 | yes | elide middle |
| `plan_outline` | user | 40 | 0 | 800 | no | elide middle |
| `findings` (ledger summary) | user | 70 | 0 | 1500 | no | collapse oldest findings level by level, then drop oldest |
| `schema` (slice) | user | 85 | 200 | 3500 | yes (keeps 1 table) | per table: full DDL, typed columns, names only; then drop lowest-score tables |
| `few_shot` | user | 30 | 0 | 1500 | no | drop lowest-score example first |
| `tool_results` (recent) | user | 60 | 0 | 2500 | no | rows to 2 rows, to stats, to the id line; then drop oldest |
| `error_context` | user | 95 | 0 | 800 | no | elide middle |

Values live in `layout.DEFAULT_POLICIES` and can be overridden per call through
`ContextInputs.policies`. Budgets are in tokens as counted by the configured counter.

## Fitting rules (deterministic)

1. Every section is first brought under its own max with its strategy. A section that cannot
   (strategy `none`) is dropped if optional, otherwise `ContextOverflow`.
2. While the real total (messages plus `message_overhead` per message) is over the budget, the
   section with the lowest priority (ties: declared later) gives up tokens, never below its
   `min_tokens`. If it has nothing left to give and is optional, it is dropped.
3. Mandatory sections are never dropped. If nothing is left to give, `ContextOverflow` names the
   budget, the needed tokens and the per-section sizes.

`ContextBuilder.build` returns a `BuiltContext`: `messages`, `as_chat_messages()` (list of
`{"role", "content"}`), `as_langchain_messages()`, and a `ContextReport` (tokens per section,
original size, status `kept|compacted|dropped|empty`, every action with its reason
`section_max|total_budget`). `report.to_event()` is a JSON-safe `context.built` payload for the
event sink. Section text is stripped of surrounding whitespace.

## Compaction (`compaction.py`)

All pure functions; the LLM summarizer is injected and off by default.

* `compact_table(columns, rows, sql=, artifact_ids=, total_rows=)` gives an `Observation`: shape,
  head rows, per column nulls (and min/max for numeric columns, distinct count otherwise), the
  SQL and the artifact ids. `compact_text` elides the middle of long text and keeps every artifact
  id found in the text, also those in the cut part. `compact_tool_result` dispatches on shape.
* `Observation.variants()` renders from full to smallest; each keeps all artifact ids. It becomes
  an `Item` for a list section with `as_item()`.
* `history_to_ledger(turns)` folds `HistoryTurn`s into `LedgerEntry`s (claim, evidence ids,
  caveat). `LedgerEntry.from_finding(finding)` adapts `investigator.ledger.Finding`.
* Idempotent: an `Observation` or `LedgerEntry` passes through unchanged, and a rendered
  observation fed back in renders identically.
* `summarize_observation(obs, summarizer)` attaches an LLM summary only if `number_guard` passes:
  every number in the summary must appear in the source (the observation's own rendering). It is
  strict by design (rounded or derived figures are rejected). A rejected, empty or failing
  summarizer leaves the deterministic observation in place and records `summary_rejected`.

## Usage

```python
from dataworker.context import ContextBuilder, standard_sections
from dataworker.context.adapters import text2sql_inputs

inputs = text2sql_inputs(question, schema_slice, metrics=metrics, examples=examples, error=err)
inputs.findings = [LedgerEntry.from_finding(f) for f in ledger.list(run_id)]
inputs.tool_results = [compact_tool_result(r, tool="sql") for r in recent_results]

built = ContextBuilder(total_budget=8_000).build(standard_sections(inputs))
sink.emit(built.report.to_event())  # what was dropped or compacted, and why
reply = model.invoke(built.as_langchain_messages())
```

Custom layouts: build `Section`s yourself (`text` for prose, `items` of `Item`s for lists).
