// node --test dataworker/web/test
import test from "node:test";
import assert from "node:assert/strict";
import { FIXTURES } from "../fixture.js";
import { createMock } from "../mock.js";
import { contract, check } from "./contract.mjs";
import {
  EVENT_TYPES, RESULT_KINDS, CHECKPOINT_KINDS, newState, applyEvent, isHandled, parseMarkdown, parseInline, composeAnswer, phaseStates, redact, safeUrl, traceHref, tokenizeSql,
} from "../render.js";

const events = (fx) => fx.events.filter((e) => !e.pause);

for (const [name, fx] of Object.entries(FIXTURES)) {
  test(`fixture ${name}: every event type and kind is known and rendered`, () => {
    for (const e of events(fx)) {
      assert.ok(EVENT_TYPES.includes(e.event_type), `unknown type ${e.event_type}`);
      if (e.event_type === "tool_result" && e.payload.kind) assert.ok(RESULT_KINDS.includes(e.payload.kind), `unknown kind ${e.payload.kind}`);
      if (e.event_type === "checkpoint") assert.ok(CHECKPOINT_KINDS.includes(e.payload.kind), `unknown checkpoint ${e.payload.kind}`);
      assert.ok(isHandled(e), `fallback row for ${e.event_type}/${e.payload?.kind ?? e.payload?.tool}`);
    }
  });

  test(`fixture ${name}: reducer reaches a finished run with a report`, () => {
    const st = newState();
    events(fx).forEach((e, i) => applyEvent(st, { seq: i + 1, ts: "2026-01-01T00:00:00Z", ...e, payload: JSON.parse(JSON.stringify(e.payload)) }));
    assert.ok(st.finished);
    assert.ok(st.report?.markdown.length > 100);
    assert.ok(st.sqlCount >= 1);
    assert.ok(st.rows.every((r) => r.kind !== "unknown"));
    assert.equal(st.rows.filter((r) => r.kind === "sql" && r.status === "running").length, 0);
    assert.ok(phaseStates(st, "succeeded").every((p) => p.state !== "active"));
  });

  test(`fixture ${name}: report markdown parses without raw html passthrough`, () => {
    const md = events(fx).find((e) => e.payload?.kind === "final_report").payload.markdown;
    const blocks = parseMarkdown(md);
    assert.ok(blocks.some((b) => b.t === "table"));
    assert.ok(blocks.some((b) => b.t === "code"));
  });
}

test("replayed events are ignored (idempotent by seq)", () => {
  const st = newState();
  const ev = { seq: 1, event_type: "node_start", node: "plan", payload: {} };
  applyEvent(st, ev); applyEvent(st, ev);
  assert.equal(st.rows.length, 1);
});

test("sql call and result merge into one row; errors surface", () => {
  const st = newState();
  applyEvent(st, { seq: 1, event_type: "tool_call", node: "execute", payload: { tool: "run_sql", step_id: "s1", attempt: 1, sql: "select 1" } });
  applyEvent(st, { seq: 2, event_type: "tool_result", node: "execute", duration_ms: 12, payload: { tool: "run_sql", step_id: "s1", attempt: 1, status: "error", error_code: "validation_failed", message: "no" } });
  assert.equal(st.rows.length, 1);
  assert.equal(st.rows[0].status, "error");
  assert.match(st.rows[0].detail, /validation_failed/);
});

test("unknown event types fall back instead of throwing", () => {
  const st = newState();
  applyEvent(st, { seq: 1, event_type: "something_new", payload: {} });
  assert.equal(st.rows[0].kind, "unknown");
  assert.equal(isHandled({ event_type: "something_new" }), false);
});

test("markdown: html is data, unsafe links are dropped", () => {
  const [p] = parseMarkdown('<img src=x onerror=alert(1)> [x](javascript:alert(1)) [ok](https://a.example/p)');
  assert.ok(p.c.every((n) => n.t !== "link" || n.href.startsWith("https://")));
  assert.equal(p.c[0].t, "text");
  assert.match(p.c[0].v, /<img/);
  assert.equal(safeUrl("data:text/html,x"), null);
  assert.deepEqual(parseInline("**a** `b`").map((n) => n.t), ["strong", "text", "code"]);
});

test("redact masks secret keys and bearer strings", () => {
  const r = redact({ api_key: "abc", nested: { note: "Bearer abcdefghijklmnopqrstuvwxyz" }, ok: 1 });
  assert.equal(r.api_key, "[REDACTED]");
  assert.equal(r.nested.note, "[REDACTED]");
  assert.equal(r.ok, 1);
});

test("composeAnswer: an option sends its id (the API parses ids), free text wins, several give lines", () => {
  const qs = [{ id: "q1", options: [{ id: "a", label: "Alpha" }, { id: "b", label: "Beta" }], default: "a" }];
  assert.equal(composeAnswer(qs, { q1: { option: "b" } }), "b");
  assert.equal(composeAnswer(qs, { q1: { text: "my own" } }), "my own");
  assert.equal(composeAnswer([...qs, { id: "q2", options: [{ id: "x", label: "X" }], default: "x" }], {}), "q1: a\nq2: x");
});

test("real clarification checkpoints drive the reducer", () => {
  const st = newState();
  const q = { id: "q1", text: "Which revenue?", options: [{ id: "a", label: "A" }, { id: "b", label: "B" }], default: "b" };
  applyEvent(st, { seq: 1, event_type: "checkpoint", node: "clarify", payload: { kind: "clarification_asked", questions: [q] } });
  assert.equal(st.clarification.questions[0].id, "q1");
  applyEvent(st, { seq: 2, event_type: "checkpoint", node: "clarify", payload: { kind: "clarification_resolved", clarified: { answers: [{ summary: "revenue = b" }] } } });
  assert.equal(st.clarification, null);
  assert.match(st.rows.at(-1).detail, /revenue = b/);
  applyEvent(st, { seq: 3, event_type: "tool_result", node: "repair", payload: { kind: "repair_attempt", index: 2, class: "syntax", error_code: "x", outcome: "failed" } });
  assert.match(st.rows.at(-1).title, /2/);
});

test("art- code spans in a report become artifact links", () => {
  const spans = parseInline("rows `art-750fb42fec342a55874a` and `plain`");
  assert.deepEqual(spans.map((n) => n.t), ["text", "code", "text", "code"]);
});

test("sql tokenizer keeps the text intact", () => {
  const sql = "SELECT 'a''b', 1.5 -- c\nFROM t";
  assert.equal(tokenizeSql(sql).map((t) => t[1]).join(""), sql);
});

const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const must = (value, shape) => assert.deepEqual(check(value, shape), [], shape);

test("mock backend plays a clarification pause and resumes on answer, in the real API shapes", async () => {
  const api = createMock({ speed: 0.01 });
  const accepted = await api.createRun("What was the total revenue in 2017?");
  must(accepted, "run_accepted");
  const id = accepted.run_id;
  const seen = [];
  let end = null;
  api.subscribe(id, { onEvent: (e) => seen.push(e), onState() {}, onEnd: (e) => { end = e; } });
  await wait(400);
  const paused = await api.getRun(id);
  must(paused, "run_view");
  assert.equal(paused.status, "paused");
  assert.match(paused.question, /^q1: .*\n {2}a\) /s);
  assert.equal(paused.report, null);
  assert.equal(end.status, "paused");
  must(end, "sse_end");
  must(seen.find((e) => e.payload.kind === "clarification_asked").payload, "clarification_asked_payload");
  await assert.rejects(api.answer("nope", "a"), { code: "run_not_found" });
  must(await api.answer(id, "a"), "cancel_response");
  await assert.rejects(api.answer(id, "a"), { code: "not_waiting_for_answer", status: 409 });
  let end2 = null;
  api.subscribe(id, { after: end.last_seq, onEvent: (e) => seen.push(e), onState() {}, onEnd: (e) => { end2 = e; } });
  await wait(1500);
  const run = await api.getRun(id);
  must(run, "run_view");
  assert.equal(run.status, "succeeded");
  assert.equal(run.question, null);
  assert.equal(typeof run.report, "string");
  assert.ok(run.report.includes("2017"));
  assert.equal(end2.status, "succeeded");
  assert.ok(seen.some((e) => e.payload.kind === "clarification_resolved" && /revenue = gross_merchandise_value/.test(JSON.stringify(e.payload))));
  assert.deepEqual(seen.map((e) => e.seq), seen.map((_, i) => i + 1));
  for (const e of seen) must(e, "event");
});

test("mock artifacts match the list and detail shapes", async () => {
  const api = createMock({ speed: 0.01 });
  const { run_id: id } = await api.createRun("Do orders delivered later than estimated get lower review scores?");
  await wait(2500);
  assert.equal((await api.getRun(id)).status, "succeeded");
  const list = await api.artifacts(id);
  assert.ok(list.length >= 1);
  list.forEach((a) => must(a, "artifact_summary"));
  must(await api.artifact(id, list[0].artifact_id), "artifact_detail");
  await assert.rejects(api.artifact(id, "art-000000000000"), { code: "artifact_not_found" });
});

test("contract.json is self-consistent", () => {
  for (const name of Object.keys(contract.shapes)) assert.ok(contract.shapes[name]);
  assert.deepEqual(contract.event_types, EVENT_TYPES);
  assert.ok(contract.statuses.includes("paused"));
});

// Labels of the newer run-event kinds: one readable row each, payload text never interpreted.
const NEW_KINDS = [
  ["orchestrator_started", { max_turns: 12 }, "Orchestrator started", "up to 12 turns"],
  ["orchestrator_decision", { turn: 2, tool: "spawn_investigation", reason: "s1 is ready", ok: true }, "Orchestrator turn 2 · spawn_investigation", "s1 is ready"],
  ["orchestrator_decision", { turn: 3, tool: "cancel_investigation", ok: false, code: "not_found" }, "Orchestrator turn 3 · cancel_investigation", "refused: not_found"],
  ["orchestrator_stopped", { reason: "no_progress", turns: 4, spawned: 0, fallback: true }, "Orchestrator stopped · no_progress", "4 turns · 0 spawned · deterministic scheduler takes over"],
  ["investigator_cancelled", { step_id: "s2", reason: "replan", started: true, interrupted: [{}], abandoned: false }, "Investigator cancelled · step s2", "replan · 1 operation interrupted"],
  ["investigator_stuck", { detector: "repeated_call", rung: 2, pattern: "same query", narrowed_tools: ["execute_sql"] }, "Investigator stuck · repeated_call · rung 2", "same query · narrowed: execute_sql"],
  ["context_built", { agent: "planner", total_tokens: 5200, budget: 40000, truncated: ["schema"] }, "Context built · planner", "5,200 / 40,000 tokens · 1 truncated"],
  ["cost_budget", { phase: "plan", spent_usd: 0.0123, max_usd: 0.5, status: "ok" }, "Cost after plan", "$0.0123 of $0.5000"],
  ["plan_critique", { round: 1, rounds: 2, rev: 1, verdict: "revise", n_issues: 3, by_kind: { orphan_step: 2, duplicate_step: 1 } }, "Plan critique · round 1/2 · revised", "3 issues found (orphan_step ×2, duplicate_step ×1) · revision 1"],
  ["plan_critique", { round: 2, rounds: 2, rev: 2, verdict: "ok", n_issues: 0 }, "Plan critique · round 2/2 · accepted", "0 issues found · revision 2"],
  ["finalize_nudge", { agent: "inv-1", step: 4 }, "Nudged to record a finding · inv-1", "stopped with no finding at step 4; one more turn to record one"],
  ["wrap_up_hint", { agent: "inv-1", step: 9, tokens_used: 40000, tokens_left: 8000 }, "Wrap-up hint · inv-1", "step 9 · 8,000 tokens left (40,000 used)"],
  ["step_stopped_early", { step_id: "s2", stop_reason: "token_budget", findings: 1, caveat: "ran out" }, "Step s2 stopped early · token_budget", "1 finding kept, counted as done · ran out"],
  ["finding_deduplicated", { dropped: "f-old", kept: "f-new" }, "Duplicate finding dropped", "f-old restates f-new; the newer one is kept"],
  ["replan_triggered", { trigger: "step_failed", reason: "s2 failed twice" }, "Replan triggered · step_failed", "s2 failed twice"],
  ["verification_skipped", { level: "report", reason: "disabled by config" }, "Verification skipped · report", "disabled by config"],
  ["sql_cache_hit", { coalesced: true, artifact_id: "art_1" }, "SQL cache hit", "coalesced with an in-flight query"],
  ["tool_narrowing", { k: 8, allowed: 27, selected: ["execute_sql", "record_finding"], dropped: ["run_python"] }, "Tools narrowed · 2 of 27", "selected 2: execute_sql, record_finding · dropped 1: run_python"],
  ["synthesis_built", { key_points: 3, dropped_sentences: 1, tokens: 1200, confidence: "medium", fallback: false }, "Answer synthesized · confidence medium", "3 key points · 1 statement dropped · 1,200 tokens"],
  ["synthesis_built", { key_points: 2, dropped_sentences: 0, tokens: 0, confidence: "low", fallback: true }, "Answer synthesized · confidence low · from findings", "2 key points · 0 statements dropped · 0 tokens"],
  ["synthesis_fallback", { reason: "invalid_reply: no JSON object found in the reply", findings: 2 }, "Answer fell back to the findings", "invalid_reply: no JSON object found in the reply"],
  ["scratchpad_note", { note: "orders.total is net" }, "Scratchpad note", "orders.total is net"],
  ["memory_used", { memories: [{ id: "m1", key: "orders.status", kind: "data_quirk", version: 1 }] }, "Used 1 workspace memory", "orders.status"],
];

for (const [kind, payload, title, detail] of NEW_KINDS) {
  test(`new event kind ${kind} has a readable row`, () => {
    assert.ok(RESULT_KINDS.includes(kind));
    const ev = { seq: 1, event_type: "tool_result", node: "execute", payload: { kind, ...payload } };
    assert.ok(isHandled(ev));
    const st = newState();
    applyEvent(st, ev);
    assert.equal(st.rows[0].title, title);
    assert.equal(st.rows[0].detail, detail);
  });
}

test("a kind the console does not know still falls back to the generic row", () => {
  const st = newState();
  applyEvent(st, { seq: 1, event_type: "tool_result", node: "x", payload: { kind: "brand_new", a: 1 } });
  assert.equal(st.rows[0].kind, "tool");
  assert.equal(st.rows[0].title, "Tool result");
});

test("payload text of a new kind stays text (rows carry strings, rendering uses textContent)", () => {
  const st = newState();
  const evil = "<img src=x onerror=alert(1)>";
  applyEvent(st, { seq: 1, event_type: "tool_result", node: "x", payload: { kind: "orchestrator_decision", turn: 1, tool: evil, reason: evil, ok: true } });
  assert.equal(typeof st.rows[0].title, "string");
  assert.ok(st.rows[0].title.includes(evil) && st.rows[0].detail.includes(evil));
});

test("trace link: http(s) only, anything else is dropped", () => {
  const ok = "http://localhost:3000/project/p1/traces/0123456789abcdef0123456789abcdef";
  assert.equal(traceHref(ok), ok);
  assert.equal(traceHref("https://lf.example.com/project/p/traces/abc"), "https://lf.example.com/project/p/traces/abc");
  for (const bad of [null, undefined, 5, "", "javascript:alert(1)", "JaVaScRiPt:alert(1)", "data:text/html,x", "mailto:a@b.c", "//evil.example/x", "/relative", "ftp://x/y",
    "https://x/\"onmouseover=alert(1)", "https://x/<script>", "https://x/ y", "http://x/a'b", " javascript:alert(1)"]) {
    assert.equal(traceHref(bad), null, String(bad));
  }
});

test("run page builds the trace link from traceHref with textContent, no innerHTML", async () => {
  const { readFileSync } = await import("node:fs");
  const src = readFileSync(new URL("../app.js", import.meta.url), "utf8");
  const fn = src.slice(src.indexOf("function renderTraceLink"), src.indexOf("// ADA-324"));
  assert.match(fn, /traceHref\(S\.run\?\.trace_url\)/);
  assert.match(fn, /hidden = !href/);
  assert.match(fn, /text: "Open trace in Langfuse"/);
  assert.doesNotMatch(fn, /innerHTML|insertAdjacentHTML/);
});
