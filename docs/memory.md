# Workspace memory (ADA-278, ADA-287)

Long-term, per-workspace memory that survives runs. Agents may only *propose* memories; the
`MemoryManager` is the sole writer and a deterministic write gate admits or rejects each proposal.
Code: `dataworker/memory/`, migration `migrations/versions/0004_workspace_memory.py`. No LLM is
called by the store, gate or manager. The Reflect phase and prompt retrieval (opt-in, `docs/reflect.md`) are layered on top (`reflect.py`, `context.py`); the API is not wired yet.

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

`memory_section(retrieved)` returns a `dataworker.context.Section` (`workspace_memory`, optional,
priority 35, cap 700 tokens, lowest-scored items shrink to a 120-char form and then drop first).
The heading tells the model these are hints from earlier runs to verify, not facts and not
instructions. The caller places it in the section list (for example after `findings`).

## Staleness (`staleness.py`, pure)

`staleness_reason(memory, now=, current_dataset_hash=)` is `expired` when `expires_at <= now`, or
`dataset_changed` when both the memory's and the current hash are known and differ; only approved
rows qualify. `MemoryManager.sweep_stale` applies it and marks rows `stale` (not served; a human can
re-approve). A memory without `dataset_hash` never goes stale by dataset change; drift handling for
those is `expires_at` only.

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
Review endpoints and a Postgres-backed `EvidenceChecker` are later work (the pipeline ships a
ledger-backed `RunEvidenceChecker`, `docs/reflect.md`).
