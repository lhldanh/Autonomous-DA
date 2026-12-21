# Persistence and resume

What survives a process kill, and how `RunManager.resume_run` picks a run back up.

| state | store | survives a restart |
| --- | --- | --- |
| graph state (ids, `FindingRef`s, budget) | LangGraph Postgres checkpointer, thread = run id | yes |
| plan tree and step statuses | `app.plan_*` (`PostgresPlanRepository`) | yes |
| agent runs | `app.agent_run` | yes |
| events | `app.run_event` | yes |
| findings (full records) | `app.run_finding` (`PostgresFindingsLedger`) | yes (migration 0006) |
| CLI and tests | `InMemoryFindingsLedger` | no, by design |

Graph state holds only `FindingRef`s (id and one-line claim). Before the Postgres ledger, a run
resumed after a restart had refs in state and an empty in-memory ledger, so Verify found nothing.
`api/runtime.py` now builds `PostgresFindingsLedger(session_factory)` per run; the pipeline and
memory evidence checker use it unchanged (same `FindingsLedger` protocol).

## `app.run_finding` (migration `0006_run_findings.py`)

Primary key `(run_id, id)`, FK to `analysis_run` with cascade. Columns: `seq` (identity, gives
insertion order), `step_id` (nullable: the plan step that produced it), `finding` (JSONB, the
whole `Finding`), `created_at`. Because the finding is a JSON document, new optional `Finding`
fields round-trip with no migration. Append-only: a trigger refuses `UPDATE`; rows go only with
their run. `add` is idempotent on `(run_id, id)` (`ON CONFLICT DO NOTHING`), and finding ids are
deterministic (`finding_id(run_id, call_id)`), so a replayed tool call writes once.

## Step-scoped writes (`dataworker/investigator/pg_ledger.py`)

`StepScopedLedger` (runtime-checkable protocol) adds `add_for_step(findings, step_id)` (one
transaction per step) and `step_findings(run_id, step_id)`. Fan-out detects it with `isinstance`;
the in-memory ledger does not implement it, so CLI and test behaviour is unchanged.

## Resume

With `PIPELINE_INVESTIGATOR_RESUME=1`, each investigator has a separate checkpoint thread and can
continue from its last saved node. By default, recovery uses the plan step ID and stored findings.

1. Fan-out merges an investigator's private findings into the run ledger with `add_for_step`
   before it marks the step `done`.
2. On `Execute` entry, `_recover_interrupted` looks at steps left `running`. If the ledger has
   findings for the step it is marked `done` (result summary = first finding) and is not run
   again; otherwise it goes back to `pending` as before.
3. `_adopt_stored_steps` reports `done` steps whose findings are not yet in graph state (the
   node died before returning), so the findings and `done_step_ids` reach Verify.

A kill between the investigator finishing and the ledger write loses only that step's work,
which is re-run (nothing is double counted: finding ids are deterministic).

Tests: `tests/orchestrator/test_fanout_resume.py` (fakes), `tests/investigator/test_pg_ledger.py`
(`integration`, real Postgres: records, builds a fresh ledger object, reads back).
