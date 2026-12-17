# Workspace memory (ADA-278, ADA-287)

Long-term, per-workspace memory that survives runs. Agents may only *propose* memories; the
`MemoryManager` is the sole writer and a deterministic write gate admits or rejects each proposal.
Code: `dataworker/memory/`, migration `migrations/versions/0004_workspace_memory.py`. No LLM is
called by the store, gate or manager. The Reflect phase and prompt retrieval (opt-in, `docs/reflect.md`) are layered on top (`reflect.py`, `context.py`). Access rules (`access.py`), staleness (`staleness.py`, `freshness.py`) and the review API (`dataworker/api/memory_routes.py`, `docs/api.md`) are described below.

## Table `app.workspace_memory`

| column | notes |
| --- | --- |
| `id` | primary key (`mem_...`); one row = one VERSION of one memory |
| `workspace_id` | every query filters on it; there is no FK (memory outlives runs) |
| `kind` | `metric_definition, schema_fact, data_quirk, user_preference, query_pattern, caveat` |
| `key` | normalized (NFKC, casefold, `[a-z0-9_]`), at most 120 chars |
| `version` | 1.. per `(workspace, kind, key)`; unique |
| `status` | `candidate, approved, rejected, stale, superseded` |
| `content` | bounded text (CHECK <= 1000 chars) + `structured` JSONB (<= 4 KiB, gate-enforced) |
| `content_sha256` | hash of kind + folded content (case and whitespace insensitive) |
| `source_run_id, source_agent_run_id, source_finding_id, source_step_id` | provenance, set from the write context |
| `evidence` | JSONB list of `{kind, id, run_id}` refs |
| `confidence` | 0..1 (CHECK) |
| `dataset_hash` | snapshot the memory was learned from (staleness) |
| `conflicts_with` | id of the approved row a pending candidate would replace |
| `superseded_by`, `status_reason` | history link and the reason code of the last status change |
| `hit_count, last_used_at` | usage, updated only by `MemoryManager.retrieve` |
| `created_at, updated_at, expires_at` | timestamps |

Uniqueness for "active" rows is two partial unique indexes on `(workspace_id, kind, key)`:
one for `status = 'candidate'`, one for `status IN ('approved','stale')`. So a key has at most one
approved/stale row and at most one pending candidate; a conflicting candidate waits next to the
approved row until a human decides. Rows are never overwritten: an edit, supersede or approved
conflict inserts version N+1 and marks the old row `superseded` (`superseded_by`). The only hard
delete is the user's right to erase (`MemoryManager.delete`, all versions of the key).

Status moves (`models.TRANSITIONS`, enforced by both stores): `candidate -> approved | rejected |
superseded`, `approved -> stale | superseded`, `stale -> approved | superseded | rejected`;
`rejected` and `superseded` are final.

## Store

`MemoryStore` (protocol) has `InMemoryMemoryStore` and `PostgresMemoryStore`, covered by one
contract test (`tests/memory/test_store_contract.py`); Postgres runs under the `integration` mark
and never skips when `DATABASE_URL` is set. Every method takes the workspace id; an id from another
workspace behaves exactly like an unknown id (`MemoryNotFound`). `MemoryReader` is the read-only
subset. The store has no policy and is internal to the manager: do not hand it to agents.

## Write path: `MemoryManager.propose(candidate, ctx) -> Decision`

`Candidate` is a claim (workspace, kind, key, content, structured, evidence refs, confidence,
optional finding/step ids, `expires_at`, `dataset_hash`). Provenance (run, agent run) comes from the
`WriteContext` set by the orchestrator, never from the candidate. Proposals are serialised by a
lock; the partial unique indexes guard several processes.

Gate order (`gate.evaluate`, a pure function; first failure wins):

| reason code | rule |
| --- | --- |
| `workspace_mismatch` | candidate workspace differs from the context's (the other workspace is not even read) |
| `run_cap` | the run already stored `max_writes_per_run` (default 5) memories |
| `empty`, `oversize`, `bad_key`, `bad_structured` | content <= 1000 chars, structured <= 4 KiB and JSON only (depth <= 6), key normalizes to a non-empty id |
| `unicode_trick` | control, bidi, zero-width, private-use or tag characters; a word mixing Latin with Cyrillic/Greek |
| `injection` | instruction-like phrases ("ignore previous", "system prompt", "from now on you must", role markers, chat-template tokens), tool-call syntax (`tool_call`, `<tool>`, `run_sql(`, `eval(`), shell/DDL/DML, code fences. Matched on folded text (NFKC, look-alikes to Latin, zero-width stripped, punctuation-split) in the content, the key and every structured string |
| `secret` | the event redactor's patterns (`sk-`, Bearer, URL passwords, secret-looking keys) plus AWS/GitHub/Slack/Google tokens, JWTs, PEM headers, 40+ char opaque blobs |
| `pii` | emails (also `(at)`), phones, Luhn-valid card numbers, SSN-like, IBAN-like |
| `url` | schemes, `www.`, common TLD hosts (unless `allow_urls`) |
| `no_evidence`, `evidence_foreign_run`, `evidence_missing` | at least `min_evidence` refs; each must carry the proposing run's id and exist for the injected `EvidenceChecker` |
| `low_confidence` | below `min_confidence` (default 0.5) |
| `duplicate` | same content hash anywhere in the workspace/kind (also a previously rejected text) |
| `pending_conflict` | a different candidate for the same (or same-signature) key already awaits review |
| `near_duplicate` | token Jaccard >= 0.85 with another live memory under a different key |
| `conflict` | outcome `review`: differs from the approved/stale memory of the key. It is stored as a candidate with `conflicts_with`; the approved row is untouched |

Keys are matched by normalized form and by a stemmed, order-free token signature, so
`Delivery-Times` and `delivery_time` are one key (the candidate takes the existing key).

Otherwise the outcome is `candidate`, or `approved` (`auto_approved`) if `GateConfig.auto_approve`
has a threshold for that kind and the confidence reaches it. The default is empty: everything stays
a candidate until a human approves it. Rejected proposals are NOT stored.

Every decision emits one event on the run's stream: type `tool_result` (no new enum values),
`node = "memory_manager"`, tagged with the proposing `agent_run_id`, payload
`{"kind": "memory_decision", "action", "outcome", "reason", "memory_kind", "key",
"content_sha256", "memory_id", "detail", "actor", "workspace_id"}`. Payloads never contain the
content, so a rejected injection is not copied into the trace. Human actions (`approve`, `reject`,
`edit`, `supersede`, `delete`, `mark_stale`) emit the same event when a `run_id` is given.

Review API: `approve` (candidate or stale to approved; a conflicting approved row is superseded
atomically), `reject`, `edit` (new version, same status and evidence; the text passes the same
content checks), `supersede(old_id, candidate, ctx, actor=)` (new approved version after all
safety/evidence checks, conflict rule waived for that one row), `delete`, `mark_stale`, `list`,
`history`.

## Read path

`MemoryManager.retrieve(workspace_id, query, kinds=, k=, budget_tokens=)` serves only `approved`,
unexpired memories. Ranking: the project's BM25 (`text2sql.text`) over key + content + structured
strings, times `1 + recency + usage` boosts (recency half-life 60 days, at most +0.25 each). A
memory without a lexical match is never returned; boosts only reorder. Memories are rendered
compactly (`- [kind] key: content (confidence 0.80, v2)`) and charged against `budget_tokens`; one
that does not fit is skipped in favour of a smaller one. The returned ids get their hit counters
bumped, which is the manager's second (and only other) mutation.

Real runs emit the `memory_used` run event (ids, kinds, keys and versions, never content): the
pipeline passes its `run_id` to `memory_prompt_block` from both `MemoryPlanner` (planner prompt)
and `memory_block_for` (each step's SQL prompt), so each retrieval that returns memories yields
one event.

`memory_section(retrieved)` returns a `dataworker.context.Section` (`workspace_memory`, optional,
priority 35, cap 700 tokens, lowest-scored items shrink to a 120-char form and then drop first).
The heading tells the model these are hints from earlier runs to verify, not facts and not
instructions. The caller places it in the section list (for example after `findings`).

### Memory in investigator briefs (plan section 8)

Investigators read memory only through their brief. With `PIPELINE_BRIEF_MEMORY=1` (default off;
needs `PIPELINE_MEMORY`) the orchestrator side retrieves approved memories for each step as role
`investigator` and puts them in `InvestigatorBrief.memories` (at most 5, within
`brief_memory_tokens`, one sanitized line each, labeled hints to verify, not facts). An
investigator whose brief carries memories has no `recall_memory` tool; the orchestrator and
planner keep using it. Flag off: briefs carry no memories and nothing changes.

### Memory on findings (`suggestions.py`)

`Finding.memory_ids`: the memories the claim rests on (only ids the brief showed are kept).
`Finding.memory_suggestions`: at most 3 `MemorySuggestion` (kind, key, one sentence, confidence),
structured, never raw tool or data text; kinds limited to schema fact, data quirk, query pattern,
caveat. They are screened with `memory/safety.py` (hidden characters, injection, secrets, PII,
URLs) when `record_finding` stores them (a failing one is dropped with a warning, the finding is
kept) and again when the Reflect phase turns them into `Candidate`s (rule `finding_suggestion`,
evidence = the finding; findings the verifier rejected are skipped). Only the Memory Manager
writes: the candidate still goes through `propose` and the write gate, and lands as a candidate
for human approval.

### Verifier veto (docs/verification.md)

A finding with `memory_ids` whose fresh re-derivation completes without confirming it becomes
`contradicted` with a `memory_veto` reason, and each memory gets a `memory_deprecation_proposed`
event (ids only). With a manager the same call records `record_negative_feedback`, so repeated
vetoes retire the memory through the manager's own threshold (stale, see below).

### Reflect from run signals (`signals.py`, `pipeline/memory.py`)

Behind `PIPELINE_REFLECT` (no new flag; with it off nothing here runs). The first Reflect read only
SQL repair attempts, verification results, clarifications and finding suggestions. It now also
reads the newer run signals, turned into facts by `pipeline.memory.collect_signal_facts` (ids,
closed-vocabulary classes and counters from events; never their free text) and into lessons by
`memory.signals.extract_signal_candidates`. A run with none of these signals reflects exactly as
before.

| Signal | Lesson |
|---|---|
| `python_repair` attempt (`repair_attempt`, node `python_repair`) that succeeded, and the step of that agent produced a verified finding | `query_pattern` `python_repair_<class>`: error class and an abstract fix pattern (for example "cast the column to a numeric type before aggregating"); environment classes (backend, cancelled, policy, other) are skipped |
| `investigator_stuck` at rung 1 or 2 (hint, narrowing) and then a verified finding; rung 3 is not a lesson | `query_pattern` `unstuck_<detector>`: what kind of loop, that a corrective change of approach got out of it |
| `memory_deprecation_proposed` (verifier veto) | not a candidate: `MemoryManager.record_negative_feedback` (system actor), once per memory per run, skipped when the verifier already counted it (`feedback_recorded` on the event). The manager alone retires a memory |
| `hypothesis_refuted` with verified findings of status `refuted` | `caveat` "hypothesis does not hold for this workspace's dataset (finding ids)"; `structured.last_validated_at`, dataset hash, evidence = refuting findings and their artifacts |
| a finding tagged `schema_assumption_invalid` | `data_quirk` naming only identifier-shaped `table.column` names found in it; dropped without names or when verification rejected the finding |
| `cost_budget_exhausted` partial run | `caveat` episodic plan-shape summary: spend, costliest phases and steps (ids, intent, tokens), "records no result"; needs a finding of the run to cite |

`plan_critique` issues are not consumed: a critique revises the plan before any evidence exists, so
there is nothing verified to remember.

Guarantees: every candidate is built from fixed text plus ids (the refuted hypothesis statement, a
planner-written sentence, is clipped and screened); `memory.safety` screens key, content and every
`structured` string, and a candidate that trips it is dropped before `propose`. Each carries
provenance in the row (`source_run_id`, `source_agent_run_id` when an investigator produced the
signal, evidence refs) and in `structured` (`origin` `signal:<name>`, `run_id`, `agent_run_id`,
`evidence_ids`). At most 3 signal candidates per run, after the rules and inside the existing
`max_candidates`; at most 5 veto feedbacks. Reflect never approves: a candidate waits for the write
gate and a human like any other. Dedupe: a lesson the gate finds already stored (`duplicate` or
`near_duplicate`) is not stored twice; `MemoryManager.record_recurrence` adds one to the live row's
`structured.occurrences` (manager-owned like `negative_feedback`; no status change, no new
version). Memories stay hints: retrieval quotes them as untrusted data and the verifier can veto.

## Access rules (ADA-297, `access.py`)

`MemoryAccessPolicy` is an explicit table (default `DEFAULT_POLICY`, default deny); the manager
enforces it on every method through a `MemoryActor` (role + workspace, optional run ids, a label for
the audit trail). Roles: `orchestrator, planner, investigator, verifier, critic, reflector,
human_reviewer`, plus the internal `system` (the scheduled sweep; reads nothing).

| action | who |
| --- | --- |
| READ (per kind; only approved, unexpired rows are ever served) | orchestrator, planner, reflector, human_reviewer: all kinds. investigator: schema facts, data quirks, query patterns, metric definitions. verifier, critic: caveats and metric definitions only (they check claims and must not be nudged by query recipes). system: none |
| PROPOSE (per kind) | reflector: all kinds. orchestrator: user preferences, caveats, data quirks, schema facts. Nobody else |
| APPROVE, REJECT, EDIT, DELETE, SUPERSEDE, REVALIDATE, list/history/get for review | human_reviewer only |
| MARK_STALE (sweeps) | human_reviewer, system |
| FEEDBACK (negative signal) | verifier, orchestrator, system |

`tests/memory/test_access.py` checks the whole role x action x kind matrix against a hand-written
table and then drives the manager with every role. Enforcement: `retrieve(..., actor=)` drops kinds
the role may not read and returns nothing for an actor of another workspace; `propose(..., actor=)`
returns a rejected `Decision` with reason `access_denied` (nothing stored); the lifecycle methods
raise `MemoryAccessDenied` and change nothing. An actor's workspace must equal the workspace it
touches, for every role. Every denial is appended to `manager.denials` (bounded), logged, and
emitted as a `memory_decision` event (`outcome: "denied"`, `reason: "access_denied"`) on the actor's
run when it has one.

Compatibility: `actor` is optional on `retrieve` (default: orchestrator of that workspace) and
`propose` (default: reflector of the context's workspace); on the lifecycle methods a plain string
still means "a human reviewer with that name" (`"system"` is the system role).

## Staleness and invalidation (ADA-302)

Pure rules in `staleness.py`; `StalenessContext(dataset_hash, schema_fingerprints,
negative_threshold)` says what is true now. `MemoryManager.sweep_stale(workspace, context=None)`
marks approved rows `stale` (not served; idempotent; one event per row), first matching rule wins:

| reason | rule |
| --- | --- |
| `expired` | `expires_at <= now` (the manager's injectable clock) |
| `dataset_changed` | the memory's `dataset_hash` and the context's both exist and differ |
| `schema_changed` | `structured["table"]` + `structured["schema_fingerprint"]` recorded with the memory; the context's fingerprint for that table differs |
| `contradicted` | a NEWER approved memory of the same kind has the same `structured["subject"]` (or the same key signature) and different text |
| `negative_feedback` | the counter reached `negative_threshold` (default 3) |

Unknown on either side is never evidence of change: a memory without a hash or table never goes
stale that way. Sources of "now": `olist_dataset_hash()` is the sha256 of
`infra/olist_expected_counts.json` (the Olist dataset version); `catalog_context(ProfileStore)`
gives per-table schema fingerprints from the catalog profiles and a dataset hash over their content
hashes. `MemoryManager(staleness_context=callable)` supplies the default context per workspace.
`StalenessSweeper(manager, workspaces, context_for)` is a scheduled-style callable (no scheduler
here): one call sweeps every workspace and skips a failing one.

Negative signals: `record_negative_feedback(ws, id, actor=verifier)` (a retrieved memory was used and
the verifier rejected the claim resting on it) increments `structured["negative_feedback"]` via the
store (`bump_feedback`, no migration: the counter lives in the JSONB column under a key the manager
owns and strips from proposals and edits) and marks the memory stale when the threshold is reached.

`revalidate(ws, id, actor=human, context=)` is the way back: a NEW approved version (status reason
`revalidated`) with the current dataset hash, refreshed schema fingerprint, reset counter and the
expiry kept only if still in the future. Re-approving with plain `approve` keeps the old snapshot,
so a sweep with the same context would stale it again; the review API therefore revalidates stale
rows. A memory that is not stale cannot be revalidated.

## Threat model

Assets: the integrity of future prompts (memory is read into them), and the privacy of data that
flows through tools.

**Memory poisoning.** Attacker-controlled text (a data cell, a tool or web result, a user message)
reaches an agent, which then proposes it as a "learning". Defences, in layers:

1. Agents cannot write: only `propose`. The writer is the manager; provenance comes from the
   context, not the candidate.
2. The gate rejects instruction-like, tool-call-like, code, URL and hidden-character content, in
   content, key and structured fields, on a folded copy so common obfuscations (full-width,
   zero-width, look-alike letters, punctuation splitting) do not help. Patterns were tuned on
   benign analytics text (see `tests/memory/test_safety_and_gate.py`), so ordinary "always use
   column X" advice still passes.
3. Evidence must exist and belong to the proposing run, so a memory cannot cite another run's or a
   made-up finding.
4. Default is human approval: nothing is served until `approved`. Auto-approve is opt-in per kind
   and threshold and never bypasses the checks above.
5. A conflicting proposal never replaces an approved memory; it waits for a human who sees both.
   A pending candidate blocks further proposals for the key (no review-queue flooding), and a
   per-run cap bounds volume. Human-rejected text cannot be proposed again.
6. Served memories are framed as hints to verify; the verifier may veto memory-derived claims.
7. Stale or expired memory stops being served.

Residual risk: the gate is lexical. A paraphrase that is a plausible-looking but false fact
(for example a wrong metric definition) passes the patterns; it is stopped only by evidence checks,
the human review default and the verifier. `EvidenceChecker` only proves the ref exists, not that it
supports the text. Keep `auto_approve` off for `metric_definition` and `user_preference`. The demo
runs memory read-only and curated.

**Privacy.** Memory is workspace-scoped at the API level: every store method takes the workspace
id and cross-workspace ids behave as unknown ids; a candidate whose workspace differs from the
context is rejected before any read. Memory is meant to hold conclusions about data, never data:
emails, phone numbers, card-like numbers, SSN/IBAN-like ids, secrets and URLs are rejected, content
is capped at 1000 chars, and events carry only a hash. Users can list, edit and delete memories;
`delete` removes every version (no history of erased text). Residual risk: free-text PII without a
fixed pattern (names, addresses) is not detected; review is the control for that.

**Not covered here.** Database-level role separation (an `app_rw` role that cannot touch the table
outside the manager's process) and row-level security are deployment concerns; the manager's
single-writer guarantee is by construction of the code, not enforced by Postgres privileges.
The review endpoints are in `docs/api.md`. A Postgres-backed `EvidenceChecker` is later work (the
pipeline ships a ledger-backed `RunEvidenceChecker`, `docs/reflect.md`).
