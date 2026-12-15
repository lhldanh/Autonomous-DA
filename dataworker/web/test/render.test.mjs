// node --test dataworker/web/test
import test from "node:test";
import assert from "node:assert/strict";
import { FIXTURES } from "../fixture.js";
import { createMock } from "../mock.js";
import {
  EVENT_TYPES, RESULT_KINDS, newState, applyEvent, isHandled, parseMarkdown, parseInline, composeAnswer, phaseStates, redact, safeUrl, tokenizeSql,
} from "../render.js";

const events = (fx) => fx.events.filter((e) => !e.pause);

for (const [name, fx] of Object.entries(FIXTURES)) {
  test(`fixture ${name}: every event type and kind is known and rendered`, () => {
    for (const e of events(fx)) {
      assert.ok(EVENT_TYPES.includes(e.type), `unknown type ${e.type}`);
      if (e.type === "tool_result" && e.payload.kind) assert.ok(RESULT_KINDS.includes(e.payload.kind), `unknown kind ${e.payload.kind}`);
      assert.ok(isHandled(e), `fallback row for ${e.type}/${e.payload?.kind ?? e.payload?.tool}`);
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
  const ev = { seq: 1, type: "node_start", node: "plan", payload: {} };
  applyEvent(st, ev); applyEvent(st, ev);
  assert.equal(st.rows.length, 1);
});

test("sql call and result merge into one row; errors surface", () => {
  const st = newState();
  applyEvent(st, { seq: 1, type: "tool_call", node: "execute", payload: { tool: "run_sql", step_id: "s1", attempt: 1, sql: "select 1" } });
  applyEvent(st, { seq: 2, type: "tool_result", node: "execute", duration_ms: 12, payload: { tool: "run_sql", step_id: "s1", attempt: 1, status: "error", error_code: "validation_failed", message: "no" } });
  assert.equal(st.rows.length, 1);
  assert.equal(st.rows[0].status, "error");
  assert.match(st.rows[0].detail, /validation_failed/);
});

test("unknown event types fall back instead of throwing", () => {
  const st = newState();
  applyEvent(st, { seq: 1, type: "something_new", payload: {} });
  assert.equal(st.rows[0].kind, "unknown");
  assert.equal(isHandled({ type: "something_new" }), false);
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

test("composeAnswer: single question gives the label, several give lines", () => {
  const qs = [{ id: "q1", options: [{ id: "a", label: "Alpha" }, { id: "b", label: "Beta" }], default: "a" }];
  assert.equal(composeAnswer(qs, { q1: { option: "b" } }), "Beta");
  assert.equal(composeAnswer(qs, { q1: { text: "my own" } }), "my own");
  assert.equal(composeAnswer([...qs, { id: "q2", options: [{ id: "x", label: "X" }], default: "x" }], {}), "q1: Alpha\nq2: X");
});

test("sql tokenizer keeps the text intact", () => {
  const sql = "SELECT 'a''b', 1.5 -- c\nFROM t";
  assert.equal(tokenizeSql(sql).map((t) => t[1]).join(""), sql);
});

test("mock backend plays a clarification pause and resumes on answer", async () => {
  const api = createMock({ speed: 0.01 });
  const { run_id: id } = await api.createRun("What was the total revenue in 2017?", {});
  const seen = [];
  api.subscribe(id, { onEvent: (e) => seen.push(e), onState() {} });
  await new Promise((r) => setTimeout(r, 400));
  assert.equal((await api.getRun(id)).status, "paused");
  assert.ok((await api.getRun(id)).clarification.questions.length === 1);
  await api.answer(id, "Item sales");
  await new Promise((r) => setTimeout(r, 1500));
  const run = await api.getRun(id);
  assert.equal(run.status, "succeeded");
  assert.ok(run.report.markdown.includes("2017"));
  assert.ok(seen.some((e) => e.payload.answer === "Item sales"));
  assert.deepEqual(seen.map((e) => e.seq), seen.map((_, i) => i + 1));
});
