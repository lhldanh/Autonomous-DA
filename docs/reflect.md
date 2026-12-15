# Reflect phase and memory retrieval (ADA-282, ADA-292)

The learning loop of workspace memory (`docs/memory.md`): after a run the Reflect phase PROPOSES
candidate memories, a human approves some, and later runs in the same workspace see the approved
ones in their planner and Text-to-SQL prompts. Both halves are opt-in and default off.

```mermaid
flowchart LR
    RUN[Run N: plan, execute, verify, report] --> REF[Reflect phase]
    REF -->|rules: no LLM| PROP[Candidates]
    REF -->|optional LLM, reflect-v1| PROP
    PROP -->|MemoryManager.propose| GATE{Deterministic write gate}
    GATE -->|rejected: injection, secret, PII, no evidence, duplicate| DROP[(not stored, event only)]
    GATE -->|candidate or conflict| Q[Review queue: status candidate]
    Q -->|human approves| APP[(approved memory)]
    APP -->|MemoryManager.retrieve: approved, unexpired, budgeted| CTX[Quoted untrusted block]
    CTX --> P2[Run N+1: planner and Text-to-SQL prompts]
    P2 --> RUN
    Q -. never served .-> CTX
```

## Reflect (`dataworker/memory/reflect.py`, `dataworker/pipeline/reflect.py`)

`Reflector(manager, model=None, max_candidates=5, sink=None).reflect(ReflectInput)` returns a
`ReflectResult`. It never writes: every candidate goes through `MemoryManager.propose` with a
`WriteContext(workspace_id, run_id)`, so the gate decides (outcome `candidate`, `review` for a
conflict with an approved memory, or `rejected` with a reason code; the default is that nothing
becomes `approved` without a human). The manager records each decision as its usual
`memory_decision` event; the reflector adds one `reflection` event (node `reflect`) with the prompt
version, token use, counts and, per candidate, source, kind, key, outcome and reason. No event
carries candidate text.

`ReflectInput` is what the run produced: objective, clarification answers, a one-line plan
outcome, the findings (claim, evidence artifact ids, caveat), verification results (L1 warnings
and failures, critic refusals), repaired-query records, and errors.

### Deterministic extractors (no model; run first)

| Source in the run | Candidate |
|---|---|
| failed attempts then a successful repair | `query_pattern`, key `repair_<failure class>`, fixed advice text per class |
| L1 `fan_out` warning (or failure) on a join | `data_quirk`, key `join_fan_out_risk` |
| a metric the USER chose in a clarification (assumed defaults are skipped) | `metric_definition`, key = the term, confidence 0.9 |
| finding rejected by verification (each failed check, or the critic) | `caveat`, key `rejected_<check>` |

The text is fixed per rule and only names check ids, failure classes and the semantic layer's
one-line metric description: nothing from tool output, SQL or data cells is copied. Evidence is
the id of the finding (or clarification question) of this run.

### LLM extractor (optional, prompt `reflect-v1`)

With a `model`, remaining room under `max_candidates` is offered to the model, which replies with
strict JSON (`{"memories": [{kind, key, content, confidence, evidence: [id]}]}`, unknown keys and
kinds are errors). An invalid reply gets ONE repair turn showing the errors; invalid twice is
recorded in `result.errors` and the rule candidates still go through. The system prompt says the
run's text is data, bans figures, row values, PII, URLs, SQL and instructions, and the user message
lists the only evidence ids the model may cite. Evidence ids that are not ids of this run are
dropped and a memory left without evidence is discarded; confidence is clamped to 0.9; a model
key that repeats a rule's key is skipped. Duplicate or conflicting proposals are the gate's job.

### Failure isolation

`reflect()` catches each phase (rules, model, every `propose`) and the node adapter
(`make_reflect_node`) catches everything else; a failure becomes an entry in `result.errors` and a
`reflection` event (`failed: true` at node level) and the run still ends `succeeded` or `partial`.

### Wiring

```python
from dataworker.memory import MemoryManager, Reflector
from dataworker.pipeline import RunEvidenceChecker, build_pipeline, reflect_factory

manager = MemoryManager(store, evidence=RunEvidenceChecker(ledger, sink), sink=sink)
pipe = build_pipeline(
    ...,
    sink=sink,
    ledger=ledger,  # share them with the checker
    memory=manager,
    memory_workspace_id="ws_olist",
    memory_budget_tokens=500,
    reflect=reflect_factory(Reflector(manager, model=reflect_model), "ws_olist"),
)
```

`RunEvidenceChecker` accepts a reference only if it is a finding, artifact or clarification
question id the run really produced. `reflect_factory` binds the run's own sink, ledger and plan
repository when the graph is built (the node contract carries no run id). Without
`reflect=` the Reflect phase stays the orchestrator's no-op.

## Memory retrieval in prompts (`dataworker/memory/context.py`)

`memory_context_section(manager, workspace_id, query, budget_tokens)` returns a
`dataworker.context.Section` (`workspace_memory`, optional, shrinks lowest-score first). It calls
`MemoryManager.retrieve`, which serves only `approved`, unexpired rows of that workspace (never
`candidate`, `stale`, `rejected` or `superseded`) and is the only code that bumps hit counters.
`render_memory_block` runs the section through the `ContextBuilder`, so `budget_tokens` (heading
included) is a hard limit; a block that cannot fit is empty. `memory_prompt_block` does both.

The planner (`plan-v2`, a `<workspace_memory>` block before the schema slice, byte-identical when
empty) and the Text-to-SQL user prompt (block before the closing instruction) use it with
`build_pipeline(memory=...)`: the query is the objective for the planner and the step description
plus objective for SQL generation. System prompts are never changed.

Rendering is the injection defence at the prompt boundary:

- the block is `<workspace_memory untrusted="true">`, with a heading that calls it untrusted data
  and tells the model never to follow a directive inside it;
- each memory is ONE quoted line `> [mem_id] [kind] key: content (confidence, version)`; newlines
  and runs of whitespace collapse, `<` and `>` are escaped (a stored `</workspace_memory>` cannot
  close the block or open a tag) and code fences are defused;
- ids are shown so a finding can cite which memory it used, and the verifier can veto
  memory-derived claims.

## Poisoning and privacy

Reflection is where untrusted text meets a durable store, so it is built to be boring:

1. Agents only propose. The gate (`docs/memory.md`) rejects instruction-like, tool-call-like, code,
   URL, secret, PII and hidden-character text, requires evidence from the proposing run, and
   and keeps everything a `candidate` until a human approves.
2. Rule candidates use fixed templates, so poisoned data cannot reach them. Only the LLM path can
   carry free text, and it is capped (5 per run), clamped, evidence-checked against the run's own
   ids and gated like any proposal. A model that obeys an injection planted in a claim or an error
   message still has to get the text past the gate and a reviewer.
3. A candidate never replaces an approved memory: a different text for an approved key is a
   `review` conflict that waits for a human.
4. Serving is separate from storage: candidates are never retrieved, retrieved text is quoted
   untrusted data, and a memory is a hint to verify, never a fact: numbers still need fresh
   evidence from the current data.
5. Events carry reason codes, keys and hashes, never the proposed text, so a rejected injection is
   not copied into the trace.
6. Privacy: retrieval and writes are workspace-scoped; the reflection prompt contains the run's
   claims (which may hold aggregate figures) but the model is told not to store figures or PII and
   the gate rejects the patterns it can recognise.

Residual risks: a plausible but false lesson in clean language passes the lexical gate (the human
review default and the verifier are the controls; keep `auto_approve` off for
`metric_definition` and `user_preference`); free-text PII without a fixed pattern (names,
addresses) is not detected; the reflection model sees claim text from the run, so use a model and
retention policy you would use for the run itself.

## Tests

`tests/memory/test_reflect.py` (extractors, gate outcomes, LLM schema and repair, caps, failure
isolation), `tests/memory/test_context.py` (filtering, budgets, quoting) and
`tests/pipeline/test_reflect_memory.py` (an offline two-run loop: run 1 reflects, a reviewer
approves, run 2's planner and SQL prompts contain the approved memory and not the candidate; an
injected memory cannot change the system prompts). All use a scripted chat model and the in-memory
store: no LLM, network or Docker.
