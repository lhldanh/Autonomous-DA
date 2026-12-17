# Investigator (ReAct subgraph)

`dataworker/investigator/` is the investigator agent: a ReAct loop built as a LangGraph subgraph
with two nodes. It is the only thing that talks to the data; everything it does goes through the
policy gateway (`docs/tools.md`).

```
            +------------- tool calls -------------+
            v                                       |
START --> model --- no tool calls ---> END       tools --- stop condition ---> END
            |                                       ^
            +------ AI message with tool calls -----+
```

* `model` (`investigator.model`): compacts old tool results if the history is over budget, calls
  the chat model with the system prompt and only the tools visible to (agent, phase), then counts
  one step and the reply's tokens. A reply without tool calls is the final answer and ends the loop.
* `tools` (`investigator.tools`): `make_tool_node` over `PolicyGateway`, so every call is checked
  (exists, allowed for this agent and phase, valid and small arguments, budgets) and logged.
  Malformed tool calls get an error message too (providers reject a missing answer). Then it
  counts consecutive errors, collects findings recorded this round and applies the stop condition.

Only `graph.py` imports `langgraph`; everything else (`state.py` stop logic, `compaction.py`,
`ledger.py`, `tools.py`, `execute_node.py`, `prompts.py`) is plain Python plus LangChain messages.

## State

Subgraph state is small: `messages`, `findings` (id + claim refs), and counters (`steps`,
`tokens_used`, `consecutive_errors`, `tool_errors`, `stop_reason`, `final_answer`). Tool results
in `messages` are exactly what the gateway returned: a size-capped JSON of summary, head rows and
`artifact_id` (never the result set). The subgraph is compiled with `checkpointer=False`: it does
not write into the orchestrator's checkpoint; its durable outputs are the findings ledger, the
artifacts and the event log.

## Stop conditions (`InvestigatorConfig`, `StopReason`)

| Reason | When | Default |
|--------|------|---------|
| `final_answer` | the model replied without a tool call | - |
| `tool_errors` | N consecutive failed tool calls (a success resets the count) | 3 |
| `token_budget` | tokens used (in + out, from the provider's usage) reach the cap | 60 000 |
| `step_cap` | model calls reach the cap | 12 |
| `stuck` | the stuck-detection ladder ran out (see below); only with `stuck_detection` | off |

Limits are checked after each tool round, so a started round always finishes and every tool call
has its answer in the history. Cancellation (`cancel_check`) raises `RunCancelled` at the next
node boundary. The orchestrator's own budgets still apply between its nodes; the investigator's
tokens are reported through `NodeResult.tokens_used`.

## Stuck detection (`PIPELINE_STUCK_DETECTION`, default off)

The caps above stop a loop that spends too much; they do not notice one that spends it on the same
moves. With `stuck_detection` (`InvestigatorConfig.stuck_detection`, set by the pipeline flag) the
tools node keeps a small call log in the graph state (one record per call: tool, normalized
signature, result fingerprint, error class; compaction cannot erase it) and runs four
deterministic detectors on its newest records (`investigator/stuck.py`):

| Detector | Fires when | Threshold (`InvestigatorConfig`) |
|----------|------------|----------------------------------|
| `repeat` | the same tool with normalized-identical arguments, and the same result, N times in a row | `stuck_repeat_n` = 3 |
| `error_loop` | N failures of one error class with no successful call since | `stuck_error_n` = 2 |
| `oscillation` | the calls alternate A, B, A, B between two states whose results do not change | `stuck_oscillation_len` = 4 |
| `no_progress` | K results in a row add no new result content and no finding is recorded | `stuck_no_progress_k` = 4 |

Arguments are normalized before comparing: JSON keys sorted, whitespace collapsed, SQL and table
names case-folded, SQL comments, a trailing `;` and the spacing around punctuation ignored, and
explanatory fields (`purpose` ...) dropped, so two SQL texts that differ only in layout are one
call. A repeat after the data changed is not a loop: `repeat` and `oscillation` need the result
fingerprint (the result without artifact ids, provenance and timings) to match too. Artifact ids
are per call, so "new" for `no_progress` means new content behind the artifact (rows, row count,
columns), not a new id.

Each firing climbs one rung of a ladder that never goes down, and is logged as a `tool_result`
event with payload `kind: "investigator_stuck"` (detector, rung, evidence call ids, tool, pattern):

1. **Hint.** One corrective block listing what was already tried and requiring a different
   approach, built as an investigator-whitelisted `system_rules` section through the Context
   Builder's isolation rules and appended to the system prompt for the rest of the investigation.
2. **Narrow.** The repeating tool is taken away for the next model turn (`record_finding` never
   is, so the investigator can still conclude); it comes back after that turn.
3. **Stop.** `StopReason.STUCK`. The result carries `stuck_caveat`, the pattern and what was
   tried, built from the call log only. `agents.lifecycle.status_for` maps it to
   `budget_exhausted`; the fan-out records an `inconclusive` finding (no evidence ids) whose caveat
   is that text, and the report's caveats include it.

A detector looks at the newest records only, so a model that changes course after the hint
never reaches rung 2. A hard cap hit in the same round is reported instead of `stuck`. While a
detector fires, the investigator is listed in `STUCK` (a small registry); the orchestrator loop's
status block adds one `Stuck: N investigator(s) ...` line from it so the orchestrator can
`cancel_investigation`. With the flag off none of this runs: no extra state, events or prompt
text.

## Compaction

When the message list is over `compaction_budget_tokens` (estimated as chars / 4, replaceable),
tool messages older than the last `keep_last_messages` messages are replaced, oldest first and
only until it fits, by a one-line digest: `[digest] execute_sql ok: artifact=art-... rows=7`.
The artifact id stays, so older evidence can still be cited. Message order and tool-call pairing
are unchanged, the stored state is shrunk as well, and digesting is idempotent.

## Findings ledger

`record_finding(claim, evidence_artifact_ids, caveat, confidence, status, suggested_followups, memory_ids, memory_suggestions)` is a registered tool
(`investigator/tools.py`, next to the ledger and not in `dataworker/tools`, because it needs the
ledger and artifact store and `tools` must not depend on the investigator). Allowed for the
investigator in explore, execute and verify. The gateway validates the arguments (claim at most
300 characters, 1-10 evidence ids, confidence low/medium/high); the handler additionally requires
each evidence id to be an existing artifact of this run (provenance `query_id` starts with the run
id) and otherwise returns a repairable `unknown_evidence` error. The finding id is derived from
run id and tool-call id, so a replayed call stores one finding.

`Finding` also has `status` (`supported` default, `refuted`, `inconclusive`: what the evidence says
about the hypothesis), `suggested_followups` (at most 5 short sentences), `usage` (tokens, steps,
SQL calls: the producing investigator run's share, set by fan-out, not by the model) and `step_id`
(the plan step, set by fan-out). All are optional with defaults that keep the old meaning, so
findings stored before they existed still load. Evidence ids stay mandatory (the tool and the
model) except for an `inconclusive` finding: the orchestrator writes one without evidence when an
investigator crashes or times out. A caveat or follow-up containing `schema_assumption_invalid`
tells the orchestrator the schema is not what the plan assumed and triggers a replan.
`FindingsLedger` is a protocol;
`InMemoryFindingsLedger` is the only implementation so far (Postgres later).

## Orchestrator integration and single-agent mode

`make_execute_node(investigator, run_id=...)` returns an `OrchestratorNodes.execute` node. It builds
a task from the state (objective, clarification answer, plan step ids, earlier claims), runs the
subgraph once, and returns a `NodeResult`: findings, `done_step_ids` (the planned steps not yet
done, only if the investigator finished with a final answer and recorded a finding), tokens, and
diagnostic `errors` for early stops or no findings. That is single-agent mode. The multi-agent
version will invoke the same compiled graph once per `Send`; nothing in the subgraph changes.
Events from several invocations in a run stay distinct because their idempotency keys are scoped
by `invocation` (the orchestrator's step count).

Prompt: `prompts.py`, versioned by `PROMPT_VERSION` (returned in `InvestigatorResult`).

## Guaranteed, and not

Guaranteed (tested): the model is bound only to tools visible for its agent and phase, and the
gateway re-checks every call; illegal or malformed calls come back as actionable errors and the
loop continues; tool messages never exceed the gateway's byte cap and carry head rows and an
artifact id, not result sets; a finding cannot cite an artifact that does not exist or belongs to
another run; the loop always ends (step, token, error caps); cancel stops at a node boundary.

Not guaranteed: that a claim is true or follows from its evidence (the ledger checks the evidence
exists, the verifier phase judges it); that the head rows are representative; token accounting
when the provider reports no usage (falls back to the chars / 4 estimate); a model call or tool in
flight is not interrupted by cancel; findings recorded before a crash stay in the ledger but the
interrupted investigation restarts from its first message.
