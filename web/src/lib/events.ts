// Pure view-model helpers: run events -> timeline rows, phase stepper. No network, no DOM. Every
// string produced here is untrusted text; components render it as React text only.
import type { RunEvent } from "../api/types";
import { clip, fmtNumber, type TokenCount } from "./format";
import type { Loose } from "./loose";

export const PHASES = [
  { id: "understand", label: "Understand" },
  { id: "clarify", label: "Clarify" },
  { id: "explore", label: "Explore" },
  { id: "plan", label: "Plan" },
  { id: "execute", label: "Execute" },
  { id: "verify", label: "Verify" },
  { id: "report", label: "Report" },
  { id: "reflect", label: "Reflect" },
] as const;

// `payload.kind` values carried by tool_result events (docs/pipeline.md and friends).
export const RESULT_KINDS = [
  "run_started", "ambiguity_assumed", "schema_explored", "plan_saved", "replan_triggered",
  "replan_blocked", "repair_attempt", "repair_escalated", "verification", "verified", "final_report",
  "fan_out_started", "investigator_started", "investigator_finished", "fan_out_collected",
  "memory_used", "memory_decision", "memory_deprecation_proposed",
  "orchestrator_started", "orchestrator_decision", "orchestrator_stopped", "investigator_cancelled", "investigator_stuck",
  "context_built", "cost_budget", "cost_unpriced", "plan_critique", "verification_skipped", "sql_cache_hit", "tool_narrowing", "scratchpad_note",
  "finalize_nudge", "wrap_up_hint", "step_stopped_early", "finding_deduplicated",
  "synthesis_built", "synthesis_fallback", "verifier", "hypothesis_refuted",
] as const;

// `payload.kind` values carried by checkpoint events (dataworker/clarify/node.py).
export const CHECKPOINT_KINDS = [
  "clarification_asked", "clarification_resolved", "clarification_assumed", "clarification_skipped",
] as const;

export const TERMINAL: readonly string[] = ["succeeded", "failed", "partial", "cancelled"];
export const PAUSED: readonly string[] = ["paused"];

const NODE_PHASE: Record<string, string> = {
  understand: "understand", clarify: "clarify", explore: "explore", plan: "plan", planner: "plan",
  execute: "execute", text2sql: "execute", repair: "execute", verify: "verify", report: "report",
  partial: "report", reflect: "reflect",
};

export type RowKind =
  | "node" | "llm" | "sql" | "tool" | "plan" | "repair" | "verify" | "report" | "clarify"
  | "cancel" | "error" | "info" | "agent" | "unknown";
export type RowStatus = "" | "ok" | "error" | "retry" | "running";

export interface Row {
  id: string;
  seq: number | undefined;
  ts: string | undefined;
  node: string | null | undefined;
  phase: string | null;
  agentRunId: string | null;
  kind: RowKind;
  title: string;
  detail: string;
  status: RowStatus;
  durationMs: number | null;
  tokens: TokenCount | null;
  sql: string | null;
  columns: string[] | null;
  head: Loose[][] | null;
  payload: Loose;
  resultPayload?: Loose;
  artifactId?: string | null;
}

export interface Clarification {
  questions: Question[];
}
export interface QuestionOption {
  id: string;
  label: string;
  metric?: string;
}
export interface Question {
  id: string;
  text: string;
  term?: string;
  options?: QuestionOption[];
  default?: string | null;
}

export interface MemoryUse {
  id: string;
  key: string;
  kind: string;
  version: number | null;
}

export interface ReportView {
  kind: string;
  markdown: string;
  truncated: boolean;
}

export interface RunState {
  rows: Row[];
  index: Record<string, Row>;
  phase: string | null;
  seen: string[];
  lastSeq: number;
  tokens: TokenCount;
  llmCalls: number;
  sqlCount: number;
  errors: number;
  report: ReportView | null;
  memories: MemoryUse[];
  clarification: Clarification | null;
  cancelled: boolean;
  finished: boolean;
  startedTs: string | null;
  lastTs: string | null;
}

// An event as the reducer reads it: the wire shape with every field but `event_type` optional.
export type EventLike = Partial<Omit<RunEvent, "event_type">> & { event_type: string; phase?: string };

export function phaseOf(ev: EventLike, current: string | null): string | null {
  if (ev.phase && PHASES.some((p) => p.id === ev.phase)) return ev.phase;
  if (ev.phase === "partial") return "report";
  return NODE_PHASE[ev.node ?? ""] || current || null;
}

export function newState(): RunState {
  return {
    rows: [], index: {}, phase: null, seen: [], lastSeq: 0,
    tokens: { in: 0, out: 0 }, llmCalls: 0, sqlCount: 0, errors: 0,
    report: null, memories: [], clarification: null, cancelled: false, finished: false, startedTs: null, lastTs: null,
  };
}

function addRow(st: RunState, ev: EventLike, row: Partial<Row>): Row {
  const r: Row = {
    id: `r${st.rows.length}`, seq: ev.seq, ts: ev.ts, node: ev.node, phase: st.phase, agentRunId: ev.agent_run_id ?? null,
    kind: "unknown", title: "", detail: "", status: "", durationMs: null, tokens: null,
    sql: null, columns: null, head: null, payload: ev.payload ?? {}, ...row,
  };
  st.rows.push(r);
  return r;
}

function tokensOf(ev: EventLike): TokenCount | null {
  const i = ev.input_tokens ?? (ev.payload as Loose)?.input_tokens;
  const o = ev.output_tokens ?? (ev.payload as Loose)?.output_tokens;
  return i == null && o == null ? null : { in: i ?? 0, out: o ?? 0 };
}

function sqlKey(p: Loose, ev?: EventLike): string {
  return `sql:${ev?.agent_run_id ?? "-"}:${p.step_id ?? "-"}:${p.attempt ?? 0}`;
}

function toolSummary(input: Loose): string {
  if (input == null) return "";
  if (typeof input === "string") return clip(input, 140);
  if (input.sql) return clip(input.sql, 140);
  return clip(JSON.stringify(input), 140);
}

function label(node: unknown): string {
  const s = String(node ?? "node").replace(/[_-]+/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
}

// Mutates and returns `st`. Replays are idempotent: an event with a seq already seen is ignored.
export function applyEvent(st: RunState, ev: EventLike): RunState {
  if (ev.seq != null && ev.seq <= st.lastSeq) return st;
  if (ev.seq != null) st.lastSeq = ev.seq;
  if (ev.ts && !st.startedTs) st.startedTs = ev.ts;
  if (ev.ts) st.lastTs = ev.ts;
  const p: Loose = ev.payload && typeof ev.payload === "object" ? ev.payload : {};
  const ph = phaseOf(ev, st.phase);
  if (ph) {
    st.phase = ph;
    if (!st.seen.includes(ph)) st.seen.push(ph);
  }
  const tok = tokensOf(ev);
  const dur = ev.duration_ms ?? null;

  switch (ev.event_type) {
    case "node_start": {
      const row = addRow(st, ev, { kind: "node", title: `${label(ev.node)} started`, status: "running" });
      st.index[`node:${ev.node}`] = row;
      break;
    }
    case "node_end": {
      const row = st.index[`node:${ev.node}`];
      if (row && row.status === "running") {
        row.status = "ok"; row.durationMs = dur; row.title = `${label(ev.node)} finished`;
      } else addRow(st, ev, { kind: "node", title: `${label(ev.node)} finished`, status: "ok", durationMs: dur });
      if (ev.node === "reflect") st.finished = true;
      break;
    }
    case "llm_call": {
      st.llmCalls += 1;
      if (tok) { st.tokens.in += tok.in; st.tokens.out += tok.out; }
      addRow(st, ev, {
        kind: "llm", title: "Model call", detail: p.model ? String(p.model) : "", status: "ok",
        durationMs: dur, tokens: tok,
      });
      break;
    }
    case "tool_call": {
      if (p.tool === "run_sql" || p.sql) {
        st.sqlCount += 1;
        const row = addRow(st, ev, {
          kind: "sql", title: `SQL · step ${p.step_id ?? "?"} · try ${p.attempt ?? 1}`, status: "running",
          sql: String(p.sql ?? p.input?.sql ?? ""),
        });
        st.index[sqlKey(p, ev)] = row;
      } else {
        const row = addRow(st, ev, {
          kind: "tool", title: `Tool · ${p.tool ?? "call"}`, detail: toolSummary(p.input), status: "running",
        });
        st.index[`tool:${p.tool}`] = row;
      }
      break;
    }
    case "tool_result":
      toolResult(st, ev, p, dur, tok);
      break;
    case "checkpoint":
      if (!checkpoint(st, ev, p)) addRow(st, ev, { kind: "info", title: "Checkpoint saved", status: "ok" });
      break;
    case "cancel_requested":
      addRow(st, ev, { kind: "cancel", title: "Cancel requested", detail: "Stops at the next node boundary.", status: "retry" });
      break;
    case "cancelled":
      st.cancelled = true; st.finished = true;
      addRow(st, ev, { kind: "cancel", title: "Run cancelled", status: "error" });
      break;
    case "error": {
      st.errors += 1;
      for (const r of st.rows) if (r.status === "running" && r.node === ev.node) r.status = "error";
      addRow(st, ev, {
        kind: "error", title: `Error${p.source ? ` · ${p.source}` : ""}${p.error_type ? ` · ${p.error_type}` : ""}`,
        detail: clip(p.message ?? "", 300), status: "error", durationMs: dur,
      });
      break;
    }
    default:
      addRow(st, ev, { kind: "unknown", title: String(ev.event_type ?? "event"), status: "" });
  }
  return st;
}

// Clarification checkpoints. Returns false for any other checkpoint.
function checkpoint(st: RunState, ev: EventLike, p: Loose): boolean {
  switch (p.kind) {
    case "clarification_asked": {
      const qs: Question[] = Array.isArray(p.questions) ? p.questions : [];
      st.clarification = { questions: qs };
      addRow(st, ev, {
        kind: "clarify", title: "Waiting for your answer", status: "retry",
        detail: qs.map((q) => clip(q.text, 100)).join(" · "),
      });
      return true;
    }
    case "clarification_resolved":
    case "clarification_assumed": {
      st.clarification = null;
      const c = p.clarified ?? {};
      const said = (Array.isArray(c.answers) ? c.answers : []).map((a: Loose) => a.summary).filter(Boolean).join("; ");
      const assumed = p.kind === "clarification_assumed";
      addRow(st, ev, {
        kind: "clarify", title: assumed ? "Default assumed" : "Answer received",
        detail: clip(said || (Array.isArray(c.assumptions) ? c.assumptions.join(" ") : ""), 240), status: assumed ? "retry" : "ok",
      });
      return true;
    }
    case "clarification_skipped":
      addRow(st, ev, { kind: "clarify", title: "No clarification needed", status: "ok" });
      return true;
    default:
      return false;
  }
}

const list = (v: unknown): Loose[] => (Array.isArray(v) ? v : []);
const plural = (n: number, one: string, many: string): string => (n === 1 ? one : many);

function toolResult(st: RunState, ev: EventLike, p: Loose, dur: number | null, tok: TokenCount | null): void {
  switch (p.kind) {
    case "run_started":
      addRow(st, ev, { kind: "info", title: "Run started", detail: clip(p.objective, 200), status: "ok" });
      return;
    case "ambiguity_assumed":
      addRow(st, ev, {
        kind: "info", title: "Ambiguity noted", status: "retry",
        detail: Array.isArray(p.notes) ? clip(p.notes.join(" "), 240) : "",
      });
      return;
    case "schema_explored": {
      const t = list(p.tables);
      addRow(st, ev, {
        kind: "info", title: `Schema explored · ${t.length} table${t.length === 1 ? "" : "s"}`,
        detail: clip(t.join(", "), 200), status: "ok",
      });
      return;
    }
    case "plan_saved":
      addRow(st, ev, {
        kind: "plan", title: `Plan saved · revision ${p.rev ?? "?"}`, status: "ok",
        detail: `${p.steps ?? "?"} step${p.steps === 1 ? "" : "s"}${p.replan ? ` · replan: ${clip(p.replan.reason ?? "", 120)}` : ""}`,
      });
      return;
    case "replan_triggered":
    case "replan_blocked": {
      const blocked = p.kind === "replan_blocked";
      addRow(st, ev, {
        kind: "plan", title: `${blocked ? "Replan blocked" : "Replan triggered"}${p.trigger ? ` · ${clip(p.trigger, 60)}` : ""}`,
        detail: clip(blocked && p.blocked_by ? `blocked by ${p.blocked_by}` : p.reason ?? "", 240), status: blocked ? "error" : "retry",
      });
      return;
    }
    case "plan_critique": {
      if (p.verdict === "revise_failed") {
        addRow(st, ev, { kind: "plan", title: "Plan critique failed", detail: clip(p.error ?? "", 240), status: "error" });
        return;
      }
      const n = Number(p.n_issues ?? 0);
      const revised = p.verdict === "revise";
      const kinds = p.by_kind && typeof p.by_kind === "object" ? Object.entries(p.by_kind).map(([k, c]) => `${k} ×${c}`).join(", ") : "";
      addRow(st, ev, {
        kind: "plan", title: `Plan critique · round ${p.round ?? "?"}${p.rounds ? `/${p.rounds}` : ""} · ${revised ? "revised" : "accepted"}`,
        detail: clip(`${n} issue${n === 1 ? "" : "s"} found${kinds ? ` (${kinds})` : ""} · revision ${p.rev ?? "?"}`, 240),
        status: revised ? "retry" : "ok",
      });
      return;
    }
    case "finalize_nudge":
      addRow(st, ev, {
        kind: "agent", title: `Nudged to record a finding · ${clip(p.agent ?? "?", 60)}`,
        detail: `stopped with no finding at step ${p.step ?? "?"}; one more turn to record one`, status: "retry",
      });
      return;
    case "wrap_up_hint":
      addRow(st, ev, {
        kind: "agent", title: `Wrap-up hint · ${clip(p.agent ?? "?", 60)}`,
        detail: `step ${p.step ?? "?"} · ${fmtNumber(p.tokens_left ?? 0)} tokens left (${fmtNumber(p.tokens_used ?? 0)} used)`, status: "retry",
      });
      return;
    case "step_stopped_early":
      addRow(st, ev, {
        kind: "agent", title: `Step ${p.step_id ?? "?"} stopped early · ${clip(p.stop_reason ?? "?", 60)}`,
        detail: clip(`${p.findings ?? 0} finding${p.findings === 1 ? "" : "s"} kept, counted as done${p.caveat ? ` · ${p.caveat}` : ""}`, 240), status: "retry",
      });
      return;
    case "finding_deduplicated":
      addRow(st, ev, {
        kind: "verify", title: "Duplicate finding dropped",
        detail: clip(`${p.dropped ?? "?"} restates ${p.kept ?? "?"}; the newer one is kept`, 200), status: "ok",
      });
      return;
    case "synthesis_built": {
      const fb = p.fallback === true;
      const dropped = Number(p.dropped_sentences ?? 0);
      addRow(st, ev, {
        kind: "report", title: `Answer synthesized · confidence ${p.confidence ?? "?"}${fb ? " · from findings" : ""}`,
        detail: clip(`${p.key_points ?? 0} key points · ${dropped} statement${dropped === 1 ? "" : "s"} dropped · ${fmtNumber(p.tokens ?? 0)} tokens`, 200),
        status: fb ? "retry" : "ok",
      });
      return;
    }
    case "synthesis_fallback":
      addRow(st, ev, {
        kind: "report", title: "Answer fell back to the findings",
        detail: clip(p.reason ?? "", 240), status: "retry",
      });
      return;
    case "orchestrator_started":
      addRow(st, ev, { kind: "agent", title: "Orchestrator started", detail: `up to ${p.max_turns ?? "?"} turns`, status: "ok" });
      return;
    case "orchestrator_decision": {
      const refused = p.ok === false;
      addRow(st, ev, {
        kind: "agent", title: `Orchestrator turn ${p.turn ?? "?"} · ${clip(p.tool ?? "?", 60)}`,
        detail: clip(refused ? `refused: ${p.code ?? "error"}${p.message ? ` · ${p.message}` : ""}` : p.reason ?? "", 240),
        status: refused ? "retry" : "ok",
      });
      return;
    }
    case "orchestrator_stopped":
      addRow(st, ev, {
        kind: "agent", title: `Orchestrator stopped · ${clip(p.reason ?? "?", 60)}`,
        detail: clip(`${p.turns ?? "?"} turns · ${p.spawned ?? "?"} spawned${p.fallback ? " · deterministic scheduler takes over" : ""}${p.error ? ` · ${p.error}` : ""}`, 240),
        status: p.error ? "error" : "ok",
      });
      return;
    case "investigator_cancelled": {
      const n = list(p.interrupted).length;
      addRow(st, ev, {
        kind: "agent", title: `Investigator cancelled · step ${p.step_id ?? "?"}`,
        detail: clip(`${p.reason ?? "?"}${p.started === false ? " · before it started" : ""}${n ? ` · ${n} operation${n === 1 ? "" : "s"} interrupted` : ""}${p.abandoned ? " · abandoned" : ""}`, 240),
        status: "error",
      });
      return;
    }
    case "investigator_stuck":
      addRow(st, ev, {
        kind: "agent", title: `Investigator stuck · ${clip(p.detector ?? "?", 60)} · rung ${p.rung ?? "?"}`,
        detail: clip(`${p.pattern ?? ""}${list(p.narrowed_tools).length ? ` · narrowed: ${p.narrowed_tools.join(", ")}` : ""}`, 240),
        status: "retry",
      });
      return;
    case "context_built": {
      const n = list(p.truncated).length;
      addRow(st, ev, {
        kind: "info", title: `Context built · ${clip(p.agent ?? "?", 60)}`,
        detail: `${fmtNumber(p.total_tokens ?? 0)} / ${fmtNumber(p.budget ?? 0)} tokens · ${n} truncated${p.over_budget ? " · over budget" : ""}`, status: p.over_budget ? "retry" : "ok",
      });
      return;
    }
    case "cost_budget": {
      const usd = (v: unknown) => (typeof v === "number" ? `$${v.toFixed(4)}` : "?");
      addRow(st, ev, {
        kind: "info", title: `Cost after ${clip(p.phase ?? "?", 60)}`,
        detail: `${usd(p.spent_usd)}${p.max_usd != null ? ` of ${usd(p.max_usd)}` : ""}${p.status && p.status !== "ok" ? ` · ${clip(p.status, 40)}` : ""}`,
        status: p.status === "ok" || p.status == null ? "ok" : "retry",
      });
      return;
    }
    case "cost_unpriced":
      addRow(st, ev, {
        kind: "info", title: `Cost not priced · ${clip(p.model ?? "?", 60)}`,
        detail: clip(`${p.caller ?? ""}${p.enforcement ? ` · ${p.enforcement}` : ""}${p.max_usd != null ? ` · limit ${p.max_usd} USD cannot be enforced` : ""}`, 240), status: "retry",
      });
      return;
    case "verification_skipped":
      addRow(st, ev, { kind: "verify", title: `Verification skipped · ${clip(p.level ?? "?", 60)}`, detail: clip(p.reason ?? "", 200), status: "retry" });
      return;
    case "sql_cache_hit":
      addRow(st, ev, {
        kind: "info", title: "SQL cache hit", status: "ok",
        detail: p.coalesced ? "coalesced with an in-flight query" : "served from the run's cache",
      });
      return;
    case "tool_narrowing": {
      const sel = list(p.selected);
      const dropped = list(p.dropped);
      addRow(st, ev, {
        kind: "tool", title: `Tools narrowed · ${sel.length} of ${p.allowed ?? "?"}`,
        detail: clip(`selected ${sel.length}: ${sel.join(", ")}${dropped.length ? ` · dropped ${dropped.length}: ${dropped.join(", ")}` : ""}`, 240), status: "ok",
      });
      return;
    }
    case "scratchpad_note":
      addRow(st, ev, { kind: "info", title: "Scratchpad note", detail: clip(p.note ?? p.text ?? p.content ?? "", 240), status: "ok" });
      return;
    case "repair_attempt":
      addRow(st, ev, {
        kind: "repair", title: `Repair attempt ${p.index ?? ""}`.trim(),
        detail: clip([p.class, p.error_code, p.outcome].filter(Boolean).join(" · "), 200),
        status: p.outcome === "success" ? "ok" : "retry", durationMs: dur,
      });
      return;
    case "repair_escalated":
      addRow(st, ev, {
        kind: "repair", title: "Repair gave up", detail: clip(`${p.reason ?? ""} (${p.attempts ?? "?"} attempts)`, 240), status: "error",
      });
      return;
    case "verification": {
      const crit = p.critic?.verdict;
      addRow(st, ev, {
        kind: "verify", title: `Finding ${p.finding_id ?? ""} checked`.trim(),
        detail: `severity ${p.severity ?? "?"}${crit ? ` · critic: ${crit}` : ""}`,
        status: p.severity === "error" || crit === "unsupported" ? "error" : p.severity === "warning" ? "retry" : "ok",
      });
      return;
    }
    case "verifier": {
      // The verifier agent re-derives a claim under its own budget; it may wrap up early or
      // salvage a verdict from the numbers it already reproduced.
      const reasons = list(p.reasons).map(String);
      const budget = [
        p.budget_tokens != null ? `${fmtNumber(p.tokens_used ?? 0)} / ${fmtNumber(p.budget_tokens)} tokens` : "",
        p.budget_steps != null ? `${p.steps ?? 0} / ${p.budget_steps} steps` : "",
      ].filter(Boolean).join(" · ");
      const notes = [p.wrapped_up ? "wrapped up before the cap" : "", p.salvaged ? "verdict salvaged from reproduced numbers" : "", p.memory_veto ? "memory veto" : ""].filter(Boolean);
      const bad = p.verdict === "contradicted";
      addRow(st, ev, {
        kind: "verify", title: `Verifier ${p.finding_id ?? ""} · ${p.verdict ?? "?"}`.replace(/\s+/g, " ").trim(),
        detail: clip([`stop ${p.stop ?? "?"}`, budget, ...notes, reasons[0] ?? ""].filter(Boolean).join(" · "), 300),
        status: bad ? "error" : p.verdict === "confirmed" && !p.salvaged ? "ok" : "retry", durationMs: dur,
      });
      return;
    }
    case "verified": {
      const rejected = p.rejected && typeof p.rejected === "object" ? Object.entries(p.rejected) : [];
      const steps = p.steps ? Object.entries(p.steps).map(([k, v]) => `${v} ${k}`).join(", ") : "";
      // retry feedback: why each step was rejected, carried into the next attempt's brief
      const feedback = rejected.map(([sid, why]) => `${sid}: ${why}`).join(" · ");
      const repeated = list(p.repeated_sql);
      addRow(st, ev, {
        kind: "verify", title: `Verification ${p.verdict ?? ""}`.trim(), status: p.verdict === "pass" ? "ok" : "retry",
        detail: rejected.length || repeated.length ? clip([steps, feedback && `rejected: ${feedback}`, repeated.length && `identical query repeated: ${repeated.join(", ")}`].filter(Boolean).join(" · "), 300) : steps,
      });
      return;
    }
    case "hypothesis_refuted":
      addRow(st, ev, {
        kind: "verify", title: `Hypothesis ${p.hypothesis_id ?? "?"} refuted`,
        detail: clip(`steps ${list(p.steps).join(", ") || "?"}; a refuted hypothesis is a result, not a failure`, 200), status: "ok",
      });
      return;
    case "fan_out_started": {
      const n = Array.isArray(p.agent_run_ids) ? p.agent_run_ids.length : list(p.step_ids).length;
      addRow(st, ev, {
        kind: "agent", title: `Fan-out wave ${p.wave ?? 0} · ${n} investigator${n === 1 ? "" : "s"}`, status: "ok",
        detail: clip(`Steps ${(p.step_ids ?? []).join(", ")}${p.max_parallel ? ` · up to ${p.max_parallel} in parallel` : ""}${p.deferred ? ` · ${p.deferred} deferred` : ""}`, 200),
      });
      return;
    }
    case "investigator_started":
      addRow(st, ev, { kind: "agent", title: `Investigator started · step ${p.step_id ?? "?"}`, status: "ok" });
      return;
    case "investigator_finished": {
      const bad = p.status === "failed" || p.status === "cancelled";
      addRow(st, ev, {
        kind: "agent", title: `Investigator ${bad ? p.status : "finished"} · step ${p.step_id ?? "?"}`,
        detail: p.error ? clip(p.error, 240) : `${p.findings ?? 0} finding${p.findings === 1 ? "" : "s"}${p.tokens ? ` · ${fmtNumber(p.tokens)} tokens` : ""}`,
        status: bad ? "error" : p.status === "budget_exhausted" ? "retry" : "ok",
      });
      return;
    }
    case "fan_out_collected": {
      const failed = list(p.failed);
      const findings = list(p.findings);
      addRow(st, ev, {
        kind: "agent", title: "Fan-out collected", status: failed.length ? "retry" : "ok",
        detail: `${list(p.done).length} done${failed.length ? `, ${failed.length} failed` : ""} · ${findings.length} ${plural(findings.length, "finding", "findings")}`,
      });
      return;
    }
    case "memory_used": {
      const ms = list(p.memories);
      // ids and keys only (never content); one entry per memory, first sighting wins
      for (const m of ms) if (m?.id && !st.memories.some((x) => x.id === m.id)) st.memories.push({ id: String(m.id), key: String(m.key ?? ""), kind: String(m.kind ?? ""), version: m.version ?? null });
      addRow(st, ev, { kind: "info", title: `Used ${ms.length} workspace memor${ms.length === 1 ? "y" : "ies"}`, detail: clip(ms.map((m) => m.key).join(", "), 200), status: "ok" });
      return;
    }
    case "memory_decision":
      addRow(st, ev, { kind: "info", title: `Memory ${p.action ?? "decision"}: ${p.outcome ?? ""}`.trim(), detail: clip(String(p.key ?? ""), 200), status: "ok" });
      return;
    case "memory_deprecation_proposed":
      addRow(st, ev, { kind: "info", title: "Memory deprecation proposed", detail: clip(String(p.key ?? p.memory_id ?? ""), 200), status: "retry" });
      return;
    case "final_report":
      st.report = { kind: p.report_kind ?? "full", markdown: String(p.markdown ?? ""), truncated: !!p.markdown_truncated };
      addRow(st, ev, {
        kind: "report", title: p.report_kind === "partial" ? "Partial report ready" : "Report ready", status: "ok",
        detail: p.markdown_truncated ? "Preview in event is truncated; full text from the run." : "",
      });
      return;
    default:
  }
  if (p.tool === "run_sql") {
    const row = st.index[sqlKey(p, ev)] ?? addRow(st, ev, { kind: "sql", title: `SQL · step ${p.step_id ?? "?"}`, sql: "" });
    row.durationMs = dur;
    row.columns = p.columns ?? null;
    row.head = p.head ?? null;
    row.artifactId = p.artifact_id ?? null;
    if (p.status === "ok") {
      row.status = "ok";
      row.detail = `${fmtNumber(p.rows ?? 0)} row${p.rows === 1 ? "" : "s"}${p.truncated ? " (truncated)" : ""}`;
    } else {
      row.status = "error";
      row.detail = clip(`${p.error_code ?? "error"}: ${p.message ?? ""}`, 300);
    }
    row.resultPayload = ev.payload;
    return;
  }
  const open = st.index[`tool:${p.tool}`];
  if (open && open.status === "running") {
    open.status = "ok"; open.durationMs = dur; open.resultPayload = ev.payload;
    open.detail = clip(open.detail + (p.output != null ? ` → ${toolSummary(p.output)}` : ""), 240);
    return;
  }
  addRow(st, ev, {
    kind: "tool", title: `Tool result${p.tool ? ` · ${p.tool}` : ""}`, detail: toolSummary(p.output ?? p),
    status: "ok", durationMs: dur, tokens: tok,
  });
}

// True when the event is rendered as something other than the generic fallback row.
export function isHandled(ev: EventLike): boolean {
  const st = newState();
  applyEvent(st, { ...ev, seq: 1 });
  return st.rows.length > 0 && st.rows.every((r) => r.kind !== "unknown");
}

export interface PhaseState {
  id: string;
  label: string;
  state: "todo" | "active" | "paused" | "done" | "skipped" | "failed";
}

export function phaseStates(st: RunState, status: string): PhaseState[] {
  const cur = st.phase;
  const curIdx = PHASES.findIndex((p) => p.id === cur);
  const ended = TERMINAL.includes(status) || st.finished;
  return PHASES.map((p, i) => {
    let state: PhaseState["state"] = "todo";
    if (ended) state = st.seen.includes(p.id) ? "done" : p.id === "clarify" ? "skipped" : status === "succeeded" ? "skipped" : "todo";
    else if (p.id === cur) state = PAUSED.includes(status) ? "paused" : "active";
    else if (curIdx > i) state = st.seen.includes(p.id) ? "done" : "skipped";
    if (ended && status !== "succeeded" && status !== "partial" && p.id === cur) state = status === "cancelled" || status === "failed" ? "failed" : "done";
    return { ...p, state };
  });
}

// POST /runs/{id}/answer takes one string. One question: the chosen option id (or free text).
// Several: one "<question id>: <answer>" line each.
export interface Pick {
  option?: string | null;
  text?: string;
}
export function composeAnswer(questions: Question[], picks: Record<string, Pick>): string {
  const parts = questions.map((q) => {
    const pick = picks[q.id] ?? {};
    const text = (pick.text ?? "").trim();
    // The API parses an option id ("b"), or free text; labels are not matched.
    const optionId = (q.options ?? []).find((o) => o.id === pick.option)?.id ?? (q.options ?? []).find((o) => o.id === q.default)?.id ?? "";
    return { id: q.id, text: text || optionId };
  });
  return parts.length === 1 ? parts[0].text : parts.map((p) => `${p.id}: ${p.text}`).join("\n");
}
