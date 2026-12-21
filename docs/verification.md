# Verification

`dataworker/verification/` implements the three verification levels of the plan (ADA-116, ADA-120,
ADA-124) and the adapter that plugs them into the orchestrator's Verify phase. L1 and L3 use Python, Polars and sqlglot. The optional L2 critic and verifier use model calls.

| Level | Module | Input | Output |
|---|---|---|---|
| L1 deterministic | `checks.py`, `deterministic.py` | finding + its evidence artifacts | `VerificationReport` of typed `CheckResult(name, severity, message, evidence_refs)` |
| L2 LLM critic | `critic.py`, `prompts.py` | `CriticInput` (question, scope, claim, SQL, preview, artifact stats) | `CriticResult` (supported / unsupported / uncertain + reasons) |
| L2 independent verifier | `agent.py` | claim, verification brief, schema and evidence IDs | Recomputed values and a verdict of confirmed, contradicted or inconclusive |
| L3 report audit | `report_audit.py` | markdown draft + findings (+ artifacts) | `ReportAudit` (claim-to-evidence mapping, coverage) |
| Adapter | `node.py` | `GraphState` | `NodeResult(verdict=...)` + events |

Severities: `info` (looked, fine), `warn` (a heuristic fired or something could not be established),
`fail` (the evidence cannot support the claim as written).

## L1: deterministic checks

`verify_deterministic(finding, artifacts) -> VerificationReport`. `artifacts` are
`EvidenceArtifact`s (table + SQL + truncation flag); `EvidenceArtifact.from_store(store, id)` and
`load_artifacts(store, ids)` build them from the artifact store. Evidence ids that cannot be read
are a `fail` (`evidence_available`). A check that raises is reported as a `warn` (`check_error`),
never skipped silently. Every check returns an `info` result when clean, so reports show what was
looked at.

| Check | Fail | Warn |
|---|---|---|
| `row_count` | empty artifact; truncated at the row cap while the claim states a total/average/count/share | truncated otherwise; one row where the claim reads multi-row ("per", "each", "top N>1", "monthly"...) |
| `null_rate` | numeric (or untyped) column entirely NULL | non-numeric column entirely NULL; any column above 50% NULL |
| `fan_out` | artifact carries both a row count and a distinct count (`n_rows` vs `n_distinct_orders`) and rows > distinct; or a joined row-level result repeats an id column while the claim counts its rows | SUM/AVG/COUNT(*) computed in a SELECT that has a JOIN (or selects from a joined subquery) without COUNT(DISTINCT); duplicate keys after a join otherwise |
| `numeric_sanity` | NaN/inf; negative count/revenue/price/amount-like column (delta/change/net/profit columns exempt); pct/share column outside 0..100% or shares summing above 100% (1% slack, fraction and percent scales) | |
| `claim_number` | none of the claim's numbers appear in any numeric cell (or the row count) | some do not (a derived figure, e.g. a growth rate) |
| `units` | claim says "0.08%" but the matching column holds fractions (0.08 means 8%) | |
| `time_window` | SQL filter does not overlap, or does not cover, the period the claim states | SQL filter is wider than the claimed period; claim states a period but the SQL has no parseable time filter |

Number matching (`numbers.py`) is rounding-aware ("1.2 million" matches 1,234,567; "9,406" must
match exactly), reads `k/M/B`, `%`, thousands separators and currency, ignores dates, ids, `Q2`
and bare years, accepts a percentage against either `12.3` or `0.123`, and is sign-insensitive
("fell 12%" is backed by -12). Time windows (`timewindow.py`) understand `>=/>/</<=/=/BETWEEN`
against date literals, `YEAR(col) = n` and `EXTRACT(YEAR FROM col) = n`, combined conjunctively
per column; OR conditions and date arithmetic are not understood and produce no window (the check
stays silent rather than guess). Claim periods: years, quarters (`Q2 2017`, `second quarter of
2017`), month + year, ISO months and days.

The duplicate-join trap (benchmarks/olist t13/t14) is covered both ways: the static shape
(`SUM(price)` over a join, `COUNT(*)` over a join) warns and points at `COUNT(DISTINCT key)`; an
artifact that reports both counts proves it (fail). The EXISTS/IN and COUNT(DISTINCT) forms stay
clean. A static warn is deliberately not a fail: a join to a unique key is fine, and L1 cannot
know; the critic and the reference comparison decide those.

## L2: LLM critic

`CriticInput` has exactly six fields (`question`, `scope`, `claim`, `sql`, `artifact_preview`, `artifact_stats`), forbids
extras, and is the only argument of `LlmCritic.review`; planner reasoning, other findings, the
ledger and chat history have no path into the prompt (tested). `build_critic_input` builds it
from a claim and artifacts (`build_preview`: shape, dtypes, first rows, truncation flag, capped; `build_artifact_stats`:
exact per-column aggregates over the whole artifact, computed by the pipeline).
The prompt is versioned (`CRITIC_PROMPT_VERSION = "critic-v3"`) and asks for one JSON object:
`{"verdict": "supported|unsupported|uncertain", "reasons": [...], "alternative_explanations": [...]}`.
Parsing is strict Pydantic (unknown keys or values are errors) with ONE repair turn that shows the
errors; if that fails too the result is `uncertain` with `valid=False` (a broken critic neither
passes nor fails a finding). Tests use a scripted fake chat model.

**The critic cannot upgrade an L1 fail.** `combine(l1, critic)` returns a `FindingVerification`
whose severity is the worse of L1's and the critic's (`supported` = info, `uncertain` = warn,
`unsupported` = fail). Tested over the full L1 x critic matrix.

## L3: report audit

`audit_report(markdown, evidence) -> ReportAudit`, built from two pure functions:
`split_claims(markdown)` (sentences and table rows containing a number; headings, code fences,
list markers, footnotes, dates, ids and bare years are not claims) and
`map_claims(claims, evidence, rejected_finding_ids=())`. `FindingEvidence` pairs a `Finding` with
its (optional) artifacts. A claim is `supported` when every number in it is found in a finding's
claim text or in that finding's artifacts, `unsupported` when some number is found nowhere, and
`labeled_unverified` when the sentence says "unverified" (reported separately, not counted as
covered). A sentence that cites finding or artifact ids (`[f-ab12]`) is checked against those
only. Findings in `rejected_finding_ids` back nothing. `coverage` = supported / all quantitative
claims (1.0 when there are none); `ok` = nothing unsupported. Strict by design: a derived number
(a percentage change computed in the report) is flagged unless some finding states it.

## Orchestrator adapter

```python
verify = make_verify_node(
    run_id=run_id,
    ledger=ledger,
    store=artifact_store,
    critic=LlmCritic(get_chat_model(...)),  # None = L1 only (the ablation)
    sink=event_sink,
    on_result=keep_for_report,
)
nodes = OrchestratorNodes(..., verify=verify)
```

For each finding in state that has not been judged yet, the node loads the ledger entry and its
artifacts, runs L1, runs L2 only if L1 did not fail, and maps the result:

| Outcome | Verdict |
|---|---|
| all pass (warnings allowed) | `PASS` |
| any fixable fail (empty/truncated result, wrong period, NaN, claimed number missing, units, missing evidence) | `RETRY_EXECUTE` |
| any `fan_out` fail, or the critic refuted a claim (`unsupported`) | `REPLAN` (wins over retry) |
| no findings, or no new findings since a rejection | `RETRY_EXECUTE` |

Retry limits belong to the orchestrator budget (exhausting them goes to `partial`). `GraphState`
never drops findings, so a finding is judged once: passed ones are not re-verified, rejected ones
are treated as superseded once a later round brings new findings. Failure messages go to
`NodeResult.errors` (so the planner can see why); critic tokens go to `tokens_used`; an
unavailable critic is recorded as an error and leaves L1's verdict standing.

Events: one `tool_result` per verified finding (`node="verify"`, payload `kind="verification"`
with severity, non-info L1 results and the critic verdict), idempotency key
`verification:<finding>:<step>`; the same convention as `plan_saved`. No new `EventType` was added
(that would need a migration).

## In the real pipeline (`PipelineConfig`, docs/pipeline.md)

`build_pipeline` wires the verify node; the levels map to flags, all defaulting to today's
behavior:

| Flag (`PIPELINE_*`) | Default | Level |
|---|---|---|
| `VERIFY_STEP` | on | step: L1 deterministic checks of each finding (off: findings pass L1 unchecked) |
| `VERIFY_FINDING` | on | finding: the L2 critic and the verifier agent, when built (off: neither runs) |
| `VERIFY_REPORT` | on | report: L3 audit of the report's figures against the evidence (off: no audit, no coverage line) |
| `CRITIC` | off | build an `LlmCritic` (caller `critic`) when `critic=` is not passed. Off by default: a default critic would add one LLM call per finding to every run |
| `VERIFIER_AGENT` | off | build the isolated verifier agent (below) |

Each skipped level is recorded: one `tool_result` event (`kind="verification_skipped"`,
`level`, `reason`) from the verify (or report) node, and `skipped_levels` in the `verified`
event. An explicit `critic=` argument always wins over the flag, but not over `VERIFY_FINDING=0`.

With `VERIFIER_AGENT=true` the pipeline builds `VerifierAgent` on the `verifier` model caller
(`LLM_MODEL_VERIFIER`, else `LLM_MODEL`; `dataworker/llm/tiers.py`). Its gateway is separate from
the investigators': the registry's `verifier` allowlist (read-only SQL via `execute_sql`, stats,
artifact reads, `execute_python`), the run's scan budget, a private findings ledger (it cannot
write findings) and no memory. Every finding that passed L1/L2 gets one verification with its own
`agent_run` (role `verifier`) and a `kind="verifier"` event. A `contradicted` verdict rejects the
step (`rejected`, reason prefixed `verifier:`) and makes the Verify verdict `replan`, which
becomes the planner's `check_finding_rejected` trigger; `confirmed` and `inconclusive` keep the
earlier verdict (inconclusive is never reported as confirmed).

## L2b: isolated verifier agent (off by default)

`dataworker/verification/agent.py`. A second, independent look at a finding: a small agent that
re-derives the claim from the data instead of judging the investigator's work.

- **Input** (`VerifierInput`, frozen, `extra="forbid"`): the question, the claim, the evidence
  artifact ids and a `VerificationBrief` (focus points, relative/absolute tolerance, budget,
  timeout). Nothing else exists to pass: no investigator reasoning, plan, SQL, scratchpad or
  memory. `build_verifier_messages` yields exactly `[SystemMessage, HumanMessage]`; tests assert
  the literal first prompt and that sentinel text in investigator state cannot be reached.
- **Toolbox**: the registry's `verifier` role allowlist (read-only SQL tools, stats tools,
  `execute_python`) through the same `PolicyGateway`, phase `verify`. Forbidden tools (for
  example `record_finding`) are denied by the gateway, not by the prompt.
- **Verdict** (`VerifierVerdict`): `confirmed | contradicted | inconclusive`, the values it
  re-derived, per-number differences (`compare_values`: tolerance, rounding-aware, percent as
  fraction), reasons, and the artifact ids of its own successful queries. `confirmed` needs at
  least one own artifact and every claimed number matched; a timeout, budget stop, model error,
  invalid reply or missing derivation is `inconclusive`, never silently confirmed.
- **Combination**: `combine_verifier` takes the worst severity of L1/L2 and the verifier. It can
  only downgrade a finding.
- **Node**: `make_verifier_node(..., verifier=None)` returns the plain verify node (the default).
  With a verifier it re-derives findings that passed L1/L2, records a separate `agent_run` row
  (role `verifier`, parent: the orchestrator), tags its events with that `agent_run_id`, and maps
  `contradicted` to `Verdict.REPLAN` with an error the planner can read.
- **Budgets**: tokens, steps and SQL calls are sub-limits of the verifier's own `AgentBudget`.
  Every model turn re-sends the conversation plus ~5k tokens of tool definitions, so a flat 30k
  budget bought four turns. `size_verifier_budget(claim)` sizes it from the finding (unless the
  caller passes `VerificationBrief(budget=...)`): tokens = 30k floor + 3k per claimed number
  beyond two (analysis parameters such as `95% CI` do not count) + 6k when the claim cites a
  test result (p, CI, Q, Welch, regression...), clamped to a 60k ceiling; steps `5 + numbers`
  clamped to 8..12; SQL calls `4 + numbers // 2` clamped to 6..10.
- **Wrap-up notice**: when the remaining tokens are at most the larger of 20% of the budget and
  one average turn so far (or one step is left), the verifier gets a `BUDGET NOTICE` message and
  its next call is made without tools, so the reply is the verdict. A tool call after the notice
  is a `budget` stop.
- **Budget stop with the numbers reproduced**: if it still stops on `budget` and every number in
  the claim (parameters excluded) matches a number in the results of its own computing tool calls
  (not `describe_artifact` / `preview_artifact`; a p-value bound like `p<0.001` is matched by a
  smaller p-value), the verdict is `confirmed` with a `caveat:` reason, `salvaged: true` and
  `stop: budget`. Any number unmatched, a claim without numbers, a timeout: `inconclusive`.
- **Cost in the event**: the `verifier` event records `tokens_used`, `steps`, `sql_calls`,
  `call_tokens` (tokens of each model call), `tools_called`, `budget_tokens`, `budget_steps`,
  `wrapped_up` and `salvaged`. Tool results are shown to the model with lists longer than 12
  items cut, so a test statistic next to a 60-row group table is not cut off by the 8 KB cap.
- **Memory veto** (`verification/memory_veto.py`): the verifier never sees memory, so its
  re-derivation is the fresh check of a claim that rests on a memory (`Finding.memory_ids`
  non-empty). If that check completes and does not confirm the claim (`contradicted`, or
  `inconclusive` for lack of reproduced numbers), `apply_memory_veto` makes the verdict
  `contradicted` with a `memory_veto` reason (the verifier event carries `memory_veto: true`;
  REPLAN follows as for any contradiction) and `propose_deprecation` emits one
  `memory_deprecation_proposed` event per memory (node `verifier.memory`, ids only) and, when
  `make_verifier_node(memory=, memory_workspace_id=)` is given, negative feedback through the
  Memory Manager, which alone decides when a memory goes stale. A check that did not complete
  (timeout, budget, error, invalid reply) is no evidence: no veto. It needs the verifier agent;
  without it nothing re-derives the claim. Findings without memory ids are untouched.

Tests: `tests/verification/test_agent.py` (scripted model, offline). Security view of the same
agent: `docs/security.md`.

## Fault injection and ablation

`dataworker/eval/faults.py` (catalogue), `dataworker/eval/fault_ablation.py` (runner) and
`benchmarks/reports/fault_ablation_offline.{md,json}` (committed offline report). Gaps found are
in `docs/verification-gaps.md`.

**Catalogue.** 26 deterministic fault injectors, each with a known ground truth ("this run's
final answer is wrong"), over 8 scenarios on an in-memory sqlite database with real SQL: wrong
join (fan-out), dropped WHERE, off-by-one and timezone date boundaries, wrong aggregate, wrong
denominator (above 100% and plausible), `COUNT(col)` vs `COUNT(*)`, cents vs units, percent x100
and fraction-labeled-percent, injected `LIMIT`, stale artifact, evidence from another run,
finding without evidence, altered claim figure, rounding that changes a conclusion, flipped
direction, swapped ranking, wrong grain, dropped `DISTINCT`, duplicate rows, report figure altered
and an invented report claim. 65 benign perturbations (SQL formatting, column/row order, alias
rename, equivalent SQL, claim/report formatting, extra column, dtype, "12.3k") and one unperturbed
control per scenario measure false positives. The pipeline is faithful to what it computed: a
faulty SQL yields a faulty table and a claim that matches it, which is the case a verifier is for.

**Ablation.** Layers are evaluated once per case and a configuration flags a case when any of
its layers reaches FAIL: `none`, `l1_legacy` (original 7 checks), `l1` (+ new checks), `l1+l3`,
`l1+l3+l2`, `l1+l3+l2+l2b`. Output: detection (true positive), false positives on benign and on
unperturbed runs, repair success (a scripted repairer regenerates the correct run, which must
then pass the same configuration), Wilson 95% intervals, a per-category table and a
marginal-value table (what each layer adds, its solo flags, overlap with earlier layers, change
in false positives).

```bash
uv run python -m dataworker.eval.faults                       # writes benchmarks/reports/
uv run python -m dataworker.eval.faults --config l1,l1+l3 --stdout
uv run python -m dataworker.eval.faults --config my.json      # {"configs": [...], "critic_recall": 0.8}
uv run python -m dataworker.eval.faults --real                # critic with get_chat_model; costs tokens
```

**What the offline numbers mean.** L1 and L3 results are real measurements of deterministic code
on this suite. The critic (L2) and verifier (L2b) are scripted: the critic is the real `LlmCritic`
parsing path over a fake chat model whose verdict is drawn from a configurable recall and
false-positive rate (blind to report-only faults); the verifier "re-derives" the correct values
and the production `compare_values`/`decide` code judges them, so it is structurally blind to
direction words, entity names and report prose. Their recall is an input, so their rows validate
the harness arithmetic and say nothing about any model. `--real` measures the critic; the
verifier has no real mode here (it needs a sandbox gateway). The repairer is an oracle: repair
rates show that flag, repair and re-verify close the loop, not repair quality.

**New L1 checks** (`consistency.py`, appended to `ALL_CHECKS`, the new default of
`verify_deterministic`; `DEFAULT_CHECKS` is unchanged): `limit_truncation` (LIMIT n hit and the
claim counts it), `ratio_bounds` (share/rate above 100%), `near_miss_number` (a figure within 15%
of an unmatched cell), `direction_consistency` ("fell 12%" beside a positive growth column),
`distinct_claim` ("unique" claim, COUNT without DISTINCT) and `duplicate_rows` (repeated rows and
ids behind a counted claim). A test asserts the benign false-positive count does not rise.

## Verification behavior

- The verifier receives no memory in its prompt. If an independent calculation contradicts a
  memory-backed finding, [the veto logic](../dataworker/verification/memory_veto.py) proposes
  deprecation and records negative feedback through the memory manager. An inconclusive
  verification leaves the memory unchanged.
- Static fan-out detection is syntactic; it cannot tell a join on a unique key from a one-to-many
  one. A catalog-aware version (known keys per table) would remove those warnings.
- Ablation hooks: the `verify_step` / `verify_finding` / `verify_report` flags above; `critic=None` gives L1-only; passing `checks=[...]` to `verify_deterministic`
  runs a subset. A whole-node "no verification" baseline is the orchestrator's default
  `pass_verify`.
