# Context Builder and compaction (ADA-138, ADA-142)

`dataworker/context/` assembles a prompt from named sections under a hard token budget and
compacts tool results and history into small, citable records. It is self-contained: nothing in
the pipeline imports it except through the entry points listed under "Who uses it". `adapters.py`
shows how the existing text2sql objects plug in.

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

## Who uses it, budgets, isolation and events

* **Planner** (`planning/context.py`): `Planner.plan` builds its prompt through the builder, one
  section per block (system rules, objective, metrics, memory, schema slice, findings ledger,
  previous plan, replan reason, instruction), each wrapped in its tag with `Section.tag`.
  With the default budgets the messages are byte-identical to `planning.prompts.build_messages`
  (kept as the reference; a test compares them): the legacy character clips still run first and
  every default budget in tokens equals the clip in characters, and an estimated token never
  exceeds a character.
* **Investigator brief** (`agents/brief.py`): `build_investigator_context` goes through
  `build_isolated` for the investigator whitelist.
* **Verifier and critic** (`verification/context.py`): the critic prompt (`critic_messages`) and
  the verifier agent's first message (`build_verifier_messages`) go through
  `build_verifier_context`, so they get the claim and the evidence only. The claim section is the
  question and claim, the evidence section the SQL and result preview (critic) or the evidence
  handles plus the verification brief (verifier). Both sections are bare and the evidence one
  joins with the legacy separator (`Section.separator`), so with the default budgets the
  messages are byte-identical to the legacy ones (parametrized tests compare them). Each build
  emits `context_built` (agent `critic` or `verifier`, node `verify` / `verifier`); budgets come
  from `PipelineConfig.context_budgets()` (`LlmCritic(budgets=, on_context=)`,
  `VerifierAgent(budgets=)`).
* **Orchestrator** (`pipeline/nodes.py`): the orchestrator makes no model call, but every time
  the pipeline routes to plan or replan `PipelineNodes` builds its view with
  `build_orchestrator_context` (objective, plan tree outline, findings ledger from the run's
  ledger) under `PipelineParts.context_budgets` and emits `context_built` with agent
  `orchestrator`. The planner it then calls builds its own context as before. This is budget
  accounting and telemetry of what the coordinator holds, not a prompt.
* **Final report**: `pipeline/report.py` is deterministic and has no LLM prompt, so
  `build_report_context` stays the entry point for a model-written narrative; no node calls it
  because there is no such call.
* **Message history** (`investigator/compaction.py`): see below.

### Budgets

`ContextBudgets` (`context/budgets.py`) holds the per-section limits in tokens: `total`,
`system`, `objective`, `metrics`, `schema`, `plan`, `plan_node`, `findings`, `tool_results`,
`memory`, `reason`, `scratchpad` and `last_k_tool_results`. `PipelineConfig` exposes each as
`context_<name>_tokens` (env `PIPELINE_CONTEXT_<NAME>_TOKENS`) and `context_budgets()` converts
them. Pass the result as `Planner(..., budgets=cfg.context_budgets())`.

### Per-agent isolation

`context/isolation.py` keeps a whitelist of section names per agent type and `build_isolated`
removes every other section before the builder runs (default deny: an unknown name is removed
too). The removed names are in `BuiltContext.excluded`.

| Agent | Sections it may get |
|---|---|
| orchestrator | system_rules, objective, metrics, plan_outline, findings, instruction |
| planner | orchestrator's plus schema, memory, replan_reason |
| investigator | system_rules, brief, schema (the brief's slice), findings (the run's ledger), tool_results (its own), scratchpad (its own working notes, `PIPELINE_SCRATCHPAD`) |
| verifier | system_rules, claim, evidence |
| reporter | system_rules, objective, metrics, plan_outline, plan_node, findings, tool_results, instruction |

### Message history compaction

`compact_messages` shrinks messages older than the verbatim tail (the last `keep_last` messages,
or the last `keep_last_turns` assistant turns when `InvestigatorConfig.keep_last_turns` is set).
Tool results are digested first, oldest first; only if the history is still over budget are
old assistant messages collapsed: content becomes `[digest] assistant called <tool>#<call id>;
said: ...` and string arguments are clipped to 60 characters. Every tool call keeps its id, name
and argument keys, so each tool message still has its call. A collapse that would not be smaller
is skipped. Both steps are idempotent. A message marked `pinned` (`additional_kwargs["pinned"]`)
is never rewritten: the investigator's scratchpad (`build_scratchpad_context`, a `scratchpad`
section of its own under `ContextBudgets.scratchpad`) is rendered fresh for every model call
outside the message list, so it survives compaction verbatim (`docs/investigator.md`). `compact_messages_with_stats` also returns a
`CompactionStats` (tokens before and after, which calls and messages were digested).

### The `context_built` event

Every build emits a `tool_result` event with `payload.kind == "context_built"`: `agent`, `source`
(`prompt` or `history`), `budget`, `total_tokens`, per section `tokens`, `original_tokens`,
`max_tokens`, `status` and the actions taken, plus `compacted`, `dropped`, `truncated` and
`excluded`. The planner node, the orchestrator's plan routing, the critic, the verifier agent, the
investigator brief (with a sink and run id) and the investigator model node (only when history
was compacted) emit it. Emission never raises.
