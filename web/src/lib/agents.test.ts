import { describe, expect, test } from "vitest";
import { agentLabel, axisTicks, budgetBars, buildAgentTree, maxParallel, synthesizeAgents, timelineBars, totals, visibleNodes } from "./agents";
import type { Loose } from "./loose";
import { createMock } from "../mock/mock";
import { check } from "../test/contract";

const T0 = Date.parse("2026-01-01T00:00:00Z");
const ts = (ms: number): string => new Date(T0 + ms).toISOString();
let seq = 0;
const ev = (agent: string, ms: number, kind: string, payload: Loose = {}, extra: Loose = {}): Loose => ({ seq: ++seq, ts: ts(ms), event_type: "tool_result", node: "execute", agent_run_id: agent, payload: { kind, ...payload }, ...extra });

function fanout(): Loose[] {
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

describe("agent tree", () => {
  test("synthesizeAgents: orchestrator, investigators, statuses, errors, usage", () => {
    const rows = synthesizeAgents(fanout());
    expect(rows.map((r) => r.id)).toEqual(["o", "a", "b", "c"]);
    const by = Object.fromEntries(rows.map((r) => [r.id, r]));
    expect(by.o.role).toBe("orchestrator");
    expect(by.o.status).toBe("succeeded");
    expect(by.a.parent_id).toBe("o");
    expect(by.c.status).toBe("failed");
    expect(by.c.error).toBe("TimeoutError");
    expect(by.a.findings_count).toBe(2);
    expect(by.a.usage.tokens).toBe(700);
    expect(by.a.budget.max_tokens).toBe(1000);
    expect(by.a.brief_summary).toBe("Plan step s1");
    expect(synthesizeAgents([{ seq: 1, event_type: "node_start", payload: {} } as Loose])).toHaveLength(0);
  });

  test("buildAgentTree: nesting, order by start, parallelism, labels", () => {
    const T = buildAgentTree([], fanout());
    expect(T.roots).toHaveLength(1);
    expect(T.roots[0].children.map((n: Loose) => n.id)).toEqual(["a", "b", "c"]);
    expect(T.maxParallel).toBe(3);
    expect(agentLabel(T.byId.get("a")!)).toBe("Investigator · step s1");
    expect(agentLabel(T.byId.get("o")!)).toBe("Orchestrator");
    expect(T.byId.get("a")!.durationMs).toBe(900);
    expect(T.startMs).toBe(T0);
    expect(totals(T)).toEqual({ agents: 4, tokens: 1050, failed: 1, findings: 3 });
  });

  test("out-of-order events build the same tree", () => {
    const ordered = buildAgentTree([], fanout());
    const shuffled = buildAgentTree([], [...fanout()].reverse());
    const pick = (t: typeof ordered): Loose[] => t.list.map((n) => [n.id, n.status, n.parentId]);
    expect(pick(shuffled)).toEqual(pick(ordered));
    const lone = buildAgentTree([], [ev("z", 50, "investigator_finished", { status: "failed", error: "boom" })]);
    expect(lone.list[0].status).toBe("failed");
    expect(lone.roots).toHaveLength(1);
  });

  test("missing parents become roots; cycles are broken; unknown statuses survive", () => {
    const api: Loose[] = [
      { id: "child", parent_id: "ghost", role: "investigator", status: "running", usage: { tokens: 1, steps: 0, sql_calls: 0 }, budget: {}, started_at: ts(10) },
      { id: "x", parent_id: "y", role: "investigator", status: "succeeded", usage: {}, budget: {}, started_at: ts(0), finished_at: ts(5) },
      { id: "y", parent_id: "x", role: "investigator", status: "weird", usage: {}, budget: {}, started_at: ts(1) },
    ];
    const T = buildAgentTree(api, []);
    expect(T.byId.get("child")!.orphan).toBe(true);
    expect(T.roots.some((r) => r.id === "child")).toBe(true);
    expect(T.list).toHaveLength(3);
    expect(new Set(T.list.map((n) => n.id)).size).toBe(3);
    expect(T.roots.length).toBeGreaterThanOrEqual(2);
    expect(T.byId.get("y")!.status).toBe("weird");
  });

  test("api rows win on static fields; events win when they show a finish the api has not seen", () => {
    const api: Loose[] = [
      { id: "o", parent_id: null, role: "orchestrator", status: "running", usage: { tokens: 0, steps: 0, sql_calls: 0 }, budget: { max_tokens: 9000 }, started_at: ts(0) },
      { id: "a", parent_id: "o", role: "investigator", status: "running", brief_summary: "Why did late orders get lower scores?", usage: { tokens: 5, steps: 1, sql_calls: 0 }, budget: { max_tokens: 2000, max_steps: 6 }, started_at: ts(100) },
    ];
    const T = buildAgentTree(api, fanout());
    const a = T.byId.get("a")!;
    expect(a.brief).toBe("Why did late orders get lower scores?");
    expect(a.status).toBe("succeeded");
    expect(a.budget.tokens).toBe(2000);
    expect(a.usage.tokens).toBe(700);
    expect(T.byId.get("o")!.budget.tokens).toBe(9000);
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
    expect(T.byId.get("a2")!.retryOf).toBe("a");
    expect(T.byId.get("a")!.retriedBy).toBe("a2");
  });

  test("timelineBars: overlap, percent bounds, running agents extend to now", () => {
    const T = buildAgentTree([], fanout());
    const bars = timelineBars(T);
    expect(bars).toHaveLength(4);
    for (const b of bars) { expect(b.left).toBeGreaterThanOrEqual(0); expect(b.left + b.width).toBeLessThanOrEqual(100.0001); expect(b.width).toBeGreaterThan(0); }
    const [a, b] = ["a", "b"].map((id) => bars.find((x) => x.id === id)!);
    expect(a.left < b.left + b.width && b.left < a.left + a.width).toBe(true);
    const running = buildAgentTree([], fanout().slice(0, 5), { nowMs: T0 + 2000 });
    expect(timelineBars(running).find((x) => x.id === "a")!.running).toBe(true);
    expect(maxParallel([{ startMs: 0, endMs: 10, role: "investigator" }, { startMs: 10, endMs: 20, role: "investigator" }] as Loose)).toBe(1);
    expect(timelineBars({ list: [], startMs: null, endMs: null } as Loose)).toEqual([]);
    expect(axisTicks(1000, 2).map((t) => t.pct)).toEqual([0, 50, 100]);
  });

  test("budgetBars: only capped resources, clamped, flags overrun", () => {
    const bars = budgetBars({ usage: { tokens: 1500, steps: 2, sqlCalls: 0 }, budget: { tokens: 1000, steps: 8, sqlCalls: null } } as Loose);
    expect(bars.map((b) => b.key)).toEqual(["tokens", "steps"]);
    expect(bars[0].frac).toBe(1);
    expect(bars[0].over).toBe(true);
    expect(bars[1].frac).toBe(0.25);
  });

  test("visibleNodes follows the collapsed set (keyboard order)", () => {
    const T = buildAgentTree([], fanout());
    expect(visibleNodes(T.roots, new Set()).map((n) => n.id)).toEqual(["o", "a", "b", "c"]);
    expect(visibleNodes(T.roots, new Set(["o"])).map((n) => n.id)).toEqual(["o"]);
  });

  test("hostile text in agent fields is carried as plain strings", () => {
    const api: Loose[] = [{ id: "<img onerror=1>", parent_id: null, role: "investigator", status: "failed", brief_summary: "<script>alert(1)</script>", error: "<svg onload=1>", usage: {}, budget: {}, started_at: ts(0) }];
    const T = buildAgentTree(api, []);
    expect(T.list[0].brief).toBe("<script>alert(1)</script>");
    expect(typeof agentLabel(T.list[0])).toBe("string");
  });

  test("while the run is live an orchestrator known only from events stays running", () => {
    const live = buildAgentTree([], fanout(), { runActive: true });
    expect(live.byId.get("o")!.status).toBe("running");
    expect(live.byId.get("o")!.endMs).toBeNull();
    expect(buildAgentTree([], fanout(), { runActive: false }).byId.get("o")!.status).toBe("succeeded");
    const withApi = buildAgentTree([{ id: "o", parent_id: null, role: "orchestrator", status: "succeeded", usage: {}, budget: {}, started_at: ts(0), finished_at: ts(5) } as Loose], fanout(), { runActive: true });
    expect(withApi.byId.get("o")!.status).toBe("succeeded");
  });

  test("the mock fan-out fixture: 3 parallel investigators, one failed and retried, contract shapes", async () => {
    const api = createMock({ speed: 0.02 });
    const { run_id: id } = await api.createRun("How did monthly order volume develop in 2017, and which categories drove it?");
    await new Promise((r) => setTimeout(r, 4000));
    expect((await api.getRun(id)).status).toBe("succeeded");
    const agents = await api.agents(id);
    for (const a of agents) expect(check(a, "agent"), a.id).toEqual([]);
    const T = buildAgentTree(agents, []);
    const inv = T.list.filter((n) => n.role === "investigator");
    expect(inv).toHaveLength(4);
    expect(inv.filter((n) => n.status === "failed")).toHaveLength(1);
    expect(inv.some((n) => n.retryOf)).toBe(true);
    expect(inv.filter((n) => n.status === "succeeded")).toHaveLength(3);
    expect(T.maxParallel).toBeGreaterThanOrEqual(3);
    const page: Loose[] = [];
    api.subscribe(id, { after: 0, onEvent: (e) => page.push(e), onState() {}, onEnd() {} });
    expect(page.every((e) => "agent_run_id" in e)).toBe(true);
    for (const e of page) expect(check(e, "event"), `event ${e.seq}`).toEqual([]);
  }, 10000);
});
