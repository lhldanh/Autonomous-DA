import test from "node:test";
import assert from "node:assert/strict";
import { synthesizeAgents, buildAgentTree, timelineBars, maxParallel, visibleNodes, budgetBars, axisTicks, agentLabel, totals } from "../agents.js";
import { FIXTURES } from "../fixture.js";
import { createMock } from "../mock.js";
import { check } from "./contract.mjs";

const T0 = Date.parse("2026-01-01T00:00:00Z");
const ts = (ms) => new Date(T0 + ms).toISOString();
let seq = 0;
const ev = (agent, ms, kind, payload = {}, extra = {}) => ({ seq: ++seq, ts: ts(ms), event_type: "tool_result", node: "execute", agent_run_id: agent, payload: { kind, ...payload }, ...extra });

function fanout() {
  seq = 0;
  return [
    ev("o", 0, "fan_out_started", { wave: 0, agent_run_ids: ["a", "b", "c"] }),
    ev("a", 100, "investigator_started", { agent_run_id: "a", step_id: "s1", budget: { max_tokens: 1000, max_steps: 5 } }),
    ev("b", 120, "investigator_started", { agent_run_id: "b", step_id: "s2" }),
    ev("c", 140, "investigator_started", { agent_run_id: "c", step_id: "s3" }),
    ev("a", 300, "x", {}, { event_type: "llm_call", input_tokens: 400, output_tokens: 100 }),
    ev("b", 800, "investigator_finished", { agent_run_id: "b", step_id: "s2", status: "succeeded", findings: 1, tokens: 300 }),
    ev("c", 900, "investigator_finished", { agent_run_id: "c", step_id: "s3", status: "failed", findings: 0, tokens: 50, error: "TimeoutError" }),
    ev("a", 1000, "investigator_finished", { agent_run_id: "a", step_id: "s1", status: "succeeded", findings: 2, tokens: 700 }),
    ev("o", 1100, "fan_out_collected", { done: ["s1", "s2"], failed: ["s3"] }),
  ];
}

test("synthesizeAgents: orchestrator, investigators, statuses, errors, usage", () => {
  const rows = synthesizeAgents(fanout());
  assert.deepEqual(rows.map((r) => r.id), ["o", "a", "b", "c"]);
  const by = Object.fromEntries(rows.map((r) => [r.id, r]));
  assert.equal(by.o.role, "orchestrator");
  assert.equal(by.o.status, "succeeded");
  assert.equal(by.a.parent_id, "o");
  assert.equal(by.c.status, "failed");
  assert.equal(by.c.error, "TimeoutError");
  assert.equal(by.a.findings_count, 2);
  assert.equal(by.a.usage.tokens, 700);
  assert.equal(by.a.budget.max_tokens, 1000);
  assert.equal(by.a.brief_summary, "Plan step s1");
  assert.equal(synthesizeAgents([{ seq: 1, event_type: "node_start", payload: {} }]).length, 0);
});

test("buildAgentTree: nesting, order by start, parallelism, labels", () => {
  const T = buildAgentTree([], fanout());
  assert.equal(T.roots.length, 1);
  assert.deepEqual(T.roots[0].children.map((n) => n.id), ["a", "b", "c"]);
  assert.equal(T.maxParallel, 3);
  assert.equal(agentLabel(T.byId.get("a")), "Investigator · step s1");
  assert.equal(agentLabel(T.byId.get("o")), "Orchestrator");
  assert.equal(T.byId.get("a").durationMs, 900);
  assert.equal(T.startMs, T0);
  assert.deepEqual(totals(T), { agents: 4, tokens: 1050, failed: 1, findings: 3 });
});

test("out-of-order events build the same tree (finish before start, shuffled seq arrival)", () => {
  const ordered = buildAgentTree([], fanout());
  const shuffled = buildAgentTree([], [...fanout()].reverse());
  assert.deepEqual(shuffled.list.map((n) => [n.id, n.status, n.parentId]), ordered.list.map((n) => [n.id, n.status, n.parentId]));
  const lone = buildAgentTree([], [ev("z", 50, "investigator_finished", { status: "failed", error: "boom" })]);
  assert.equal(lone.list[0].status, "failed");
  assert.equal(lone.roots.length, 1);
});

test("missing parents become roots; cycles are broken; unknown statuses survive", () => {
  const api = [
    { id: "child", parent_id: "ghost", role: "investigator", status: "running", usage: { tokens: 1, steps: 0, sql_calls: 0 }, budget: {}, started_at: ts(10) },
    { id: "x", parent_id: "y", role: "investigator", status: "succeeded", usage: {}, budget: {}, started_at: ts(0), finished_at: ts(5) },
    { id: "y", parent_id: "x", role: "investigator", status: "weird", usage: {}, budget: {}, started_at: ts(1) },
  ];
  const T = buildAgentTree(api, []);
  assert.equal(T.byId.get("child").orphan, true);
  assert.ok(T.roots.some((r) => r.id === "child"));
  assert.equal(T.list.length, 3, "every agent appears exactly once despite the cycle");
  assert.equal(new Set(T.list.map((n) => n.id)).size, 3);
  assert.ok(T.roots.length >= 2);
  assert.equal(T.byId.get("y").status, "weird");
});

test("api rows win on static fields; events win when they show a finish the api has not seen", () => {
  const api = [
    { id: "o", parent_id: null, role: "orchestrator", status: "running", usage: { tokens: 0, steps: 0, sql_calls: 0 }, budget: { max_tokens: 9000 }, started_at: ts(0) },
    { id: "a", parent_id: "o", role: "investigator", status: "running", brief_summary: "Why did late orders get lower scores?", usage: { tokens: 5, steps: 1, sql_calls: 0 }, budget: { max_tokens: 2000, max_steps: 6 }, started_at: ts(100) },
  ];
  const T = buildAgentTree(api, fanout());
  const a = T.byId.get("a");
  assert.equal(a.brief, "Why did late orders get lower scores?");
  assert.equal(a.status, "succeeded", "the event stream is ahead of the api row");
  assert.equal(a.budget.tokens, 2000);
  assert.equal(a.usage.tokens, 700);
  assert.equal(T.byId.get("o").budget.tokens, 9000);
});

test("a step run again under the same parent is marked as a retry", () => {
  seq = 0;
  const evs = [
    ev("o", 0, "fan_out_started", { agent_run_ids: ["a"] }),
    ev("a", 10, "investigator_started", { agent_run_id: "a", step_id: "s3" }),
    ev("a", 500, "investigator_finished", { agent_run_id: "a", step_id: "s3", status: "failed", error: "timeout" }),
    ev("o", 600, "fan_out_started", { agent_run_ids: ["a2"] }),
    ev("a2", 610, "investigator_started", { agent_run_id: "a2", step_id: "s3" }),
    ev("a2", 900, "investigator_finished", { agent_run_id: "a2", step_id: "s3", status: "succeeded", findings: 1 }),
  ];
  const T = buildAgentTree([], evs);
  assert.equal(T.byId.get("a2").retryOf, "a");
  assert.equal(T.byId.get("a").retriedBy, "a2");
});

test("timelineBars: overlap, percent bounds, running agents extend to now", () => {
  const T = buildAgentTree([], fanout());
  const bars = timelineBars(T);
  assert.equal(bars.length, 4);
  for (const b of bars) { assert.ok(b.left >= 0 && b.left + b.width <= 100.0001, b.id); assert.ok(b.width > 0); }
  const [a, b] = ["a", "b"].map((id) => bars.find((x) => x.id === id));
  assert.ok(a.left < b.left + b.width && b.left < a.left + a.width, "a and b overlap in time");
  const running = buildAgentTree([], fanout().slice(0, 5), { nowMs: T0 + 2000 });
  const r = timelineBars(running).find((x) => x.id === "a");
  assert.equal(r.running, true);
  assert.equal(maxParallel([{ startMs: 0, endMs: 10, role: "investigator" }, { startMs: 10, endMs: 20, role: "investigator" }]), 1, "back to back is not parallel");
  assert.deepEqual(timelineBars({ list: [], startMs: null, endMs: null }), []);
  assert.deepEqual(axisTicks(1000, 2).map((t) => t.pct), [0, 50, 100]);
});

test("budgetBars: only capped resources, clamped, flags overrun", () => {
  const bars = budgetBars({ usage: { tokens: 1500, steps: 2, sqlCalls: 0 }, budget: { tokens: 1000, steps: 8, sqlCalls: null } });
  assert.deepEqual(bars.map((b) => b.key), ["tokens", "steps"]);
  assert.equal(bars[0].frac, 1); assert.equal(bars[0].over, true);
  assert.equal(bars[1].frac, 0.25);
});

test("visibleNodes follows the collapsed set (keyboard order)", () => {
  const T = buildAgentTree([], fanout());
  assert.deepEqual(visibleNodes(T.roots, new Set()).map((n) => n.id), ["o", "a", "b", "c"]);
  assert.deepEqual(visibleNodes(T.roots, new Set(["o"])).map((n) => n.id), ["o"]);
});

test("hostile text in agent fields is carried as plain strings (the view sets textContent)", () => {
  const api = [{ id: "<img onerror=1>", parent_id: null, role: "investigator", status: "failed", brief_summary: "<script>alert(1)</script>", error: "<svg onload=1>", usage: {}, budget: {}, started_at: ts(0) }];
  const T = buildAgentTree(api, []);
  assert.equal(T.list[0].brief, "<script>alert(1)</script>");
  assert.equal(typeof agentLabel(T.list[0]), "string");
});

test("the mock fan-out fixture: 3 parallel investigators, one failed and retried, contract shapes", async () => {
  const api = createMock({ speed: 0.02 });
  const { run_id: id } = await api.createRun("How did monthly order volume develop in 2017, and which categories drove it?");
  await new Promise((r) => setTimeout(r, 4000));
  const run = await api.getRun(id);
  assert.equal(run.status, "succeeded");
  const agents = await api.agents(id);
  agents.forEach((a) => assert.deepEqual(check(a, "agent"), [], a.id));
  const T = buildAgentTree(agents, []);
  const inv = T.list.filter((n) => n.role === "investigator");
  assert.equal(inv.length, 4);
  assert.equal(inv.filter((n) => n.status === "failed").length, 1);
  assert.ok(inv.some((n) => n.retryOf));
  assert.equal(inv.filter((n) => n.status === "succeeded").length, 3);
  assert.ok(T.maxParallel >= 3, `max parallel was ${T.maxParallel}`);
  const page = [];
  api.subscribe(id, { after: 0, onEvent: (e) => page.push(e), onState() {}, onEnd() {} });
  assert.ok(page.every((e) => "agent_run_id" in e));
  page.forEach((e) => assert.deepEqual(check(e, "event"), [], `event ${e.seq}`));
  assert.ok(FIXTURES.fanout.artifacts);
});

test("while the run is live an orchestrator known only from events stays running", () => {
  const live = buildAgentTree([], fanout(), { runActive: true });
  assert.equal(live.byId.get("o").status, "running");
  assert.equal(live.byId.get("o").endMs, null);
  const finished = buildAgentTree([], fanout(), { runActive: false });
  assert.equal(finished.byId.get("o").status, "succeeded");
  const withApi = buildAgentTree([{ id: "o", parent_id: null, role: "orchestrator", status: "succeeded", usage: {}, budget: {}, started_at: ts(0), finished_at: ts(5) }], fanout(), { runActive: true });
  assert.equal(withApi.byId.get("o").status, "succeeded", "the api row is authoritative");
});
