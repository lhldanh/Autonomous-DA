# Clarification flow

When an objective hides a decision that changes the answer ("total revenue in 2017": item
prices, plus freight, or money paid?), the agent asks instead of guessing. Code:
`dataworker/clarify/` (`models`, `detector`, `answer`, `node`).

## Detection

`AmbiguityDetector.detect(objective)` returns at most **2** questions (`MAX_QUESTIONS`), each with
2 to 4 options (ids `a`..`d`) and a default option.

1. **Semantic layer** (always, deterministic): `SemanticLayer.ambiguity()` terms such as revenue,
   sales or delivery time become one question each; options are the candidate metrics. The default
   is, in order: `defaults={"revenue": ...}` given to the detector, the term's `default` field in
   `dataworker/text2sql/data/metrics.json` (revenue -> `revenue_incl_freight`, as gold task t12
   counts), the first candidate.
   A question that already pins a definition ("revenue including freight") yields nothing.
2. **LLM check** (optional, only if a chat model is given and slots remain): the model returns
   JSON with at most the remaining number of questions. Malformed output, invalid questions,
   duplicates of semantic terms and model errors are dropped silently: the check can add
   questions but can never block a run.

## Graph integration

```python
sink = InMemoryEventSink()  # or PostgresEventSink
flow = ClarificationFlow(sink, AmbiguityDetector(model=chat_model), interactive=True)
graph = build_graph(
    flow.nodes(), budgets, checkpointer, sink=sink, clarification_payload=flow.pause_payload
)
```

`flow.nodes(base)` wraps `base.understand` (a base node asking for clarification itself wins)
and installs `clarify`. The graph's existing pause node is the single `interrupt()` site; its
payload is `{"question": <plain text>, "questions": [<structured, with options and default>]}`.

```mermaid
flowchart LR
    U[Understand + detect] -->|no ambiguity| E[Explore]
    U -->|questions| C[Clarify] --> P[pause: interrupt] -->|answer| U2[Understand]
    U2 -->|parse answer| E
```

* No ambiguity: skipped, nothing pauses (`clarification_skipped` event).
* Interactive: `clarification_asked` event, then pause. Resume with `RunManager.answer(...)` or
  `graph.invoke(resume_input(answer), config)`.
* Non-interactive (`interactive=False`, eval and CLI `--yes`): never pauses. Each default is
  applied and recorded as an explicit `clarification_assumed` event whose
  `clarified.assumptions` lists "Assumed revenue = gross_merchandise_value because the
  question was not answered."

## Answers

`parse_answer` accepts, per question: an option id (`b`), its number (`2`), a metric name
(`revenue_incl_freight`), or free text. Several questions: `b, a`, newline/`;` separated, or
labelled (`q2: a; q1 = b`). Free text that names a governed metric pins that definition; other
free text is carried into the objective verbatim. An unanswered question uses its default and is
listed in `assumptions`. One round only: after an answer the run proceeds.

## Where results live

`GraphState` is unchanged (it keeps the 500-char question and answer). Structured data is stored as
run events of type `checkpoint` (no schema change), with `payload.kind` one of
`clarification_asked | clarification_resolved | clarification_assumed | clarification_skipped`
and idempotency keys `clarify:<kind>`, so a node re-run after resume reuses the stored questions
instead of calling the LLM again. `load_clarified_objective(sink, run_id)` returns the
`ClarifiedObjective`: `objective` (original plus a "Clarifications" block), `metric_definitions`
(`MetricDef.render()` text for the planner and SQL prompts), `metrics` (their names), `answers`, `assumptions`.

## Tests

`tests/clarify/`: detector with scripted fake chat models, answer parsing, the t12 question
(`What was the total revenue in 2017?`) at detector level, and the real orchestrator graph with an
in-memory checkpointer through pause and resume, skip, and non-interactive modes.
