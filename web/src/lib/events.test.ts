import { describe, expect, test } from "vitest";
import { CHECKPOINT_KINDS, RESULT_KINDS, applyEvent, composeAnswer, isHandled, newState, phaseStates, type Question } from "./events";
import { FIXTURES } from "../mock/fixture";
import { contract } from "../test/contract";
import type { Loose } from "./loose";

const events = (fx: Loose): Loose[] => fx.events.filter((e: Loose) => !e.pause);

describe.each(Object.entries(FIXTURES))("fixture %s", (_name, fx) => {
  test("every event type and kind is known and rendered", () => {
    for (const e of events(fx)) {
      expect(contract.event_types, `unknown type ${e.event_type}`).toContain(e.event_type);
      if (e.event_type === "tool_result" && e.payload.kind) expect(RESULT_KINDS, `unknown kind ${e.payload.kind}`).toContain(e.payload.kind);
      if (e.event_type === "checkpoint") expect(CHECKPOINT_KINDS, `unknown checkpoint ${e.payload.kind}`).toContain(e.payload.kind);
      expect(isHandled(e), `fallback row for ${e.event_type}/${e.payload?.kind ?? e.payload?.tool}`).toBe(true);
    }
  });

  test("reducer reaches a finished run with a report", () => {
    const st = newState();
    events(fx).forEach((e, i) => applyEvent(st, { seq: i + 1, ts: "2026-01-01T00:00:00Z", ...e, payload: JSON.parse(JSON.stringify(e.payload)) }));
    expect(st.finished).toBeTruthy();
    expect(st.report!.markdown.length).toBeGreaterThan(100);
    expect(st.sqlCount).toBeGreaterThanOrEqual(1);
    expect(st.rows.every((r) => r.kind !== "unknown")).toBe(true);
    expect(st.rows.filter((r) => r.kind === "sql" && r.status === "running")).toHaveLength(0);
    expect(phaseStates(st, "succeeded").every((p) => p.state !== "active")).toBe(true);
  });
});

describe("reducer", () => {
  test("replayed events are ignored (idempotent by seq)", () => {
    const st = newState();
    const ev = { seq: 1, event_type: "node_start", node: "plan", payload: {} };
    applyEvent(st, ev as Loose); applyEvent(st, ev as Loose);
    expect(st.rows).toHaveLength(1);
  });

  test("sql call and result merge into one row; errors surface", () => {
    const st = newState();
    applyEvent(st, { seq: 1, event_type: "tool_call", node: "execute", payload: { tool: "run_sql", step_id: "s1", attempt: 1, sql: "select 1" } } as Loose);
    applyEvent(st, { seq: 2, event_type: "tool_result", node: "execute", duration_ms: 12, payload: { tool: "run_sql", step_id: "s1", attempt: 1, status: "error", error_code: "validation_failed", message: "no" } } as Loose);
    expect(st.rows).toHaveLength(1);
    expect(st.rows[0].status).toBe("error");
    expect(st.rows[0].detail).toMatch(/validation_failed/);
  });

  test("unknown event types fall back instead of throwing", () => {
    const st = newState();
    applyEvent(st, { seq: 1, event_type: "something_new", payload: {} } as Loose);
    expect(st.rows[0].kind).toBe("unknown");
    expect(isHandled({ event_type: "something_new" })).toBe(false);
  });

  test("composeAnswer: an option sends its id, free text wins, several give lines", () => {
    const qs = [{ id: "q1", options: [{ id: "a", label: "Alpha" }, { id: "b", label: "Beta" }], default: "a" }] as Loose as Question[];
    expect(composeAnswer(qs, { q1: { option: "b" } })).toBe("b");
    expect(composeAnswer(qs, { q1: { text: "my own" } })).toBe("my own");
    expect(composeAnswer([...qs, { id: "q2", options: [{ id: "x", label: "X" }], default: "x" } as Loose], {})).toBe("q1: a\nq2: x");
  });

  test("real clarification checkpoints drive the reducer", () => {
    const st = newState();
    const q = { id: "q1", text: "Which revenue?", options: [{ id: "a", label: "A" }, { id: "b", label: "B" }], default: "b" };
    applyEvent(st, { seq: 1, event_type: "checkpoint", node: "clarify", payload: { kind: "clarification_asked", questions: [q] } } as Loose);
    expect(st.clarification!.questions[0].id).toBe("q1");
    applyEvent(st, { seq: 2, event_type: "checkpoint", node: "clarify", payload: { kind: "clarification_resolved", clarified: { answers: [{ summary: "revenue = b" }] } } } as Loose);
    expect(st.clarification).toBeNull();
    expect(st.rows.at(-1)!.detail).toMatch(/revenue = b/);
    applyEvent(st, { seq: 3, event_type: "tool_result", node: "repair", payload: { kind: "repair_attempt", index: 2, class: "syntax", error_code: "x", outcome: "failed" } } as Loose);
    expect(st.rows.at(-1)!.title).toMatch(/2/);
  });

  test("a kind the console does not know still falls back to the generic row", () => {
    const st = newState();
    applyEvent(st, { seq: 1, event_type: "tool_result", node: "x", payload: { kind: "brand_new", a: 1 } } as Loose);
    expect(st.rows[0].kind).toBe("tool");
    expect(st.rows[0].title).toBe("Tool result");
  });

  test("payload text of a new kind stays text", () => {
    const st = newState();
    const evil = "<img src=x onerror=alert(1)>";
    applyEvent(st, { seq: 1, event_type: "tool_result", node: "x", payload: { kind: "orchestrator_decision", turn: 1, tool: evil, reason: evil, ok: true } } as Loose);
    expect(typeof st.rows[0].title).toBe("string");
    expect(st.rows[0].title.includes(evil) && st.rows[0].detail!.includes(evil)).toBe(true);
  });
});

const NEW_KINDS: Array<[string, Loose, string, string]> = [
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


describe.each(NEW_KINDS)("new event kind %s", (kind, payload, title, detail) => {
  test("has a readable row", () => {
    expect(RESULT_KINDS).toContain(kind);
    const ev = { seq: 1, event_type: "tool_result", node: "execute", payload: { kind, ...payload } };
    expect(isHandled(ev)).toBe(true);
    const st = newState();
    applyEvent(st, ev as Loose);
    expect(st.rows[0].title).toBe(title);
    expect(st.rows[0].detail).toBe(detail);
  });
});

// Kinds the legacy console did not render at all: the backend emits them, the new console shows a row.
const BACKEND_KINDS: Array<[string, Loose, RegExp]> = [
  ["verifier", { budget: { used: 2, max: 4 }, wrapped_up: true, salvaged: 1 }, /./],
  ["hypothesis_refuted", { hypothesis: "H1", reason: "rows say otherwise" }, /./],
  ["cost_unpriced", { model: "x-model" }, /./],
  ["memory_deprecation_proposed", { key: "orders.total" }, /./],
];
describe.each(BACKEND_KINDS)("backend kind %s", (kind, payload) => {
  test("is handled and never throws", () => {
    const ev = { seq: 1, event_type: "tool_result", node: "x", payload: { kind, ...payload } };
    expect(RESULT_KINDS).toContain(kind);
    expect(isHandled(ev)).toBe(true);
    const st = newState();
    applyEvent(st, ev as Loose);
    expect(st.rows[0].title).toBeTruthy();
    expect(st.rows[0].kind).not.toBe("unknown");
  });
});
