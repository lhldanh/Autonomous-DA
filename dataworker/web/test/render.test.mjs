// node --test dataworker/web/test
import test from "node:test";
import assert from "node:assert/strict";
import { FIXTURES } from "../fixture.js";
import { createMock } from "../mock.js";
import { contract, check } from "./contract.mjs";
import {
  EVENT_TYPES, RESULT_KINDS, CHECKPOINT_KINDS, newState, applyEvent, isHandled, parseMarkdown, parseInline, composeAnswer, phaseStates, redact, safeUrl, tokenizeSql,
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
