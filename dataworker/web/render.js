// Pure view-model helpers: run events -> timeline rows, phase stepper, markdown -> AST/DOM.
// No network and no globals, so `node --test` can load it. Everything that ends up on screen is
// set with textContent / setAttribute, never innerHTML: all text here is untrusted.

import { splitSentences, citationsOf, numbersOf, ART_ID } from "./evidence.js";

export const PHASES = [
  { id: "understand", label: "Understand" },
  { id: "clarify", label: "Clarify" },
  { id: "explore", label: "Explore" },
  { id: "plan", label: "Plan" },
  { id: "execute", label: "Execute" },
  { id: "verify", label: "Verify" },
  { id: "report", label: "Report" },
  { id: "reflect", label: "Reflect" },
];

// Event types the backend may emit (docs/run-events.md).
export const EVENT_TYPES = [
  "node_start", "node_end", "llm_call", "tool_call", "tool_result",
  "checkpoint", "cancel_requested", "cancelled", "error",
];

// `payload.kind` values carried by tool_result events (docs/pipeline.md and friends).
export const RESULT_KINDS = [
  "run_started", "ambiguity_assumed", "schema_explored", "plan_saved", "replan_triggered",
  "replan_blocked", "repair_attempt", "repair_escalated", "verification", "verified", "final_report",
  "fan_out_started", "investigator_started", "investigator_finished", "fan_out_collected",
  "memory_used", "memory_decision",
  "orchestrator_started", "orchestrator_decision", "orchestrator_stopped", "investigator_cancelled", "investigator_stuck",
  "context_built", "cost_budget", "plan_critique", "verification_skipped", "sql_cache_hit", "tool_narrowing", "scratchpad_note",
  "finalize_nudge", "wrap_up_hint", "step_stopped_early", "finding_deduplicated",
  "synthesis_built", "synthesis_fallback",
];

// `payload.kind` values carried by checkpoint events (dataworker/clarify/node.py).
export const CHECKPOINT_KINDS = [
  "clarification_asked", "clarification_resolved", "clarification_assumed", "clarification_skipped",
];

export const TERMINAL = ["succeeded", "failed", "partial", "cancelled"];
export const PAUSED = ["paused"];

const NODE_PHASE = {
  understand: "understand", clarify: "clarify", explore: "explore", plan: "plan", planner: "plan",
  execute: "execute", text2sql: "execute", repair: "execute", verify: "verify", report: "report",
  partial: "report", reflect: "reflect",
};

export function phaseOf(ev, current) {
  if (ev.phase && PHASES.some((p) => p.id === ev.phase)) return ev.phase;
  if (ev.phase === "partial") return "report";
  return NODE_PHASE[ev.node] || current || null;
}

// ---------- formatting ----------

export function fmtDuration(ms) {
  if (ms == null || Number.isNaN(Number(ms))) return "";
  const n = Number(ms);
  if (n < 1000) return `${Math.round(n)} ms`;
  if (n < 60000) return `${(n / 1000).toFixed(n < 10000 ? 1 : 0)} s`;
  return `${Math.floor(n / 60000)} m ${Math.round((n % 60000) / 1000)} s`;
}

export function fmtNumber(n) {
  if (typeof n !== "number" || !Number.isFinite(n)) return String(n ?? "");
  return n.toLocaleString("en-US", { maximumFractionDigits: 2 });
}

export function fmtTokens(t) {
  if (!t || (t.in == null && t.out == null)) return "";
  return `${fmtNumber(t.in ?? 0)} in / ${fmtNumber(t.out ?? 0)} out`;
}

// Defence in depth: the server redacts, the client masks again before showing a payload.
const SECRET_KEY = /(api[_-]?key|passw(or)?d|passwd|secret|authorization|bearer|credential|private[_-]?key|(access|auth|refresh|session)[_-]?token|^token$)/i;
const SECRET_VALUE = /(sk-[A-Za-z0-9_-]{16,}|Bearer\s+[A-Za-z0-9._~+/=-]{16,})/g;
export function redact(value) {
  if (Array.isArray(value)) return value.map(redact);
  if (value && typeof value === "object") {
    const out = {};
    for (const [k, v] of Object.entries(value)) out[k] = SECRET_KEY.test(k) ? "[REDACTED]" : redact(v);
    return out;
  }
  if (typeof value === "string") return value.replace(SECRET_VALUE, "[REDACTED]");
  return value;
}

export function clip(s, n = 160) {
  const t = String(s ?? "").replace(/\s+/g, " ").trim();
  return t.length > n ? `${t.slice(0, n - 1)}…` : t;
}

// ---------- event reducer ----------

export function newState() {
  return {
    rows: [], index: {}, phase: null, seen: [], lastSeq: 0,
    tokens: { in: 0, out: 0 }, llmCalls: 0, sqlCount: 0, errors: 0,
    report: null, memories: [], clarification: null, cancelled: false, finished: false, startedTs: null, lastTs: null,
  };
}

function addRow(st, ev, row) {
  const r = {
    id: `r${st.rows.length}`, seq: ev.seq, ts: ev.ts, node: ev.node, phase: st.phase, agentRunId: ev.agent_run_id ?? null,
    kind: "unknown", title: "", detail: "", status: "", durationMs: null, tokens: null,
    sql: null, columns: null, head: null, payload: ev.payload ?? {}, ...row,
  };
  st.rows.push(r);
  return r;
}

function tokensOf(ev) {
  const i = ev.input_tokens ?? ev.payload?.input_tokens;
  const o = ev.output_tokens ?? ev.payload?.output_tokens;
  return i == null && o == null ? null : { in: i ?? 0, out: o ?? 0 };
}

function sqlKey(p, ev) {
  return `sql:${ev?.agent_run_id ?? "-"}:${p.step_id ?? "-"}:${p.attempt ?? 0}`;
}

function toolSummary(input) {
  if (input == null) return "";
  if (typeof input === "string") return clip(input, 140);
  if (input.sql) return clip(input.sql, 140);
  return clip(JSON.stringify(input), 140);
}

// Mutates and returns `st`. Replays are idempotent: an event with a seq already seen is ignored.
export function applyEvent(st, ev) {
  if (ev.seq != null && ev.seq <= st.lastSeq) return st;
  if (ev.seq != null) st.lastSeq = ev.seq;
  if (ev.ts && !st.startedTs) st.startedTs = ev.ts;
  if (ev.ts) st.lastTs = ev.ts;
  const p = ev.payload && typeof ev.payload === "object" ? ev.payload : {};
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
      for (const r of st.rows) if (r.status === "running" && (r.node === ev.node)) r.status = "error";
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
function checkpoint(st, ev, p) {
  switch (p.kind) {
    case "clarification_asked": {
      const qs = Array.isArray(p.questions) ? p.questions : [];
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
      const said = (Array.isArray(c.answers) ? c.answers : []).map((a) => a.summary).filter(Boolean).join("; ");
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

function toolResult(st, ev, p, dur, tok) {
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
      const t = Array.isArray(p.tables) ? p.tables : [];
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
      const n = Array.isArray(p.interrupted) ? p.interrupted.length : 0;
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
        detail: clip(`${p.pattern ?? ""}${Array.isArray(p.narrowed_tools) && p.narrowed_tools.length ? ` · narrowed: ${p.narrowed_tools.join(", ")}` : ""}`, 240),
        status: "retry",
      });
      return;
    case "context_built": {
      const n = Array.isArray(p.truncated) ? p.truncated.length : 0;
      addRow(st, ev, {
        kind: "info", title: `Context built · ${clip(p.agent ?? "?", 60)}`,
        detail: `${fmtNumber(p.total_tokens ?? 0)} / ${fmtNumber(p.budget ?? 0)} tokens · ${n} truncated${p.over_budget ? " · over budget" : ""}`, status: p.over_budget ? "retry" : "ok",
      });
      return;
    }
    case "cost_budget": {
      const usd = (v) => (typeof v === "number" ? `$${v.toFixed(4)}` : "?");
      addRow(st, ev, {
        kind: "info", title: `Cost after ${clip(p.phase ?? "?", 60)}`,
        detail: `${usd(p.spent_usd)}${p.max_usd != null ? ` of ${usd(p.max_usd)}` : ""}${p.status && p.status !== "ok" ? ` · ${clip(p.status, 40)}` : ""}`,
        status: p.status === "ok" || p.status == null ? "ok" : "retry",
      });
      return;
    }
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
      const sel = Array.isArray(p.selected) ? p.selected : [];
      const dropped = Array.isArray(p.dropped) ? p.dropped : [];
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
    case "verified":
      addRow(st, ev, {
        kind: "verify", title: `Verification ${p.verdict ?? ""}`.trim(), status: p.verdict === "pass" ? "ok" : "retry",
        detail: p.steps ? Object.entries(p.steps).map(([k, v]) => `${v} ${k}`).join(", ") : "",
      });
      return;
    case "fan_out_started": {
      const n = Array.isArray(p.agent_run_ids) ? p.agent_run_ids.length : (Array.isArray(p.step_ids) ? p.step_ids.length : 0);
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
    case "fan_out_collected":
      addRow(st, ev, {
        kind: "agent", title: "Fan-out collected", status: (p.failed ?? []).length ? "retry" : "ok",
        detail: `${(p.done ?? []).length} done${(p.failed ?? []).length ? `, ${p.failed.length} failed` : ""} · ${(p.findings ?? []).length} finding${(p.findings ?? []).length === 1 ? "" : "s"}`,
      });
      return;
    case "memory_used": {
      const ms = Array.isArray(p.memories) ? p.memories : [];
      // ids and keys only (never content); one entry per memory, first sighting wins
      for (const m of ms) if (m?.id && !st.memories.some((x) => x.id === m.id)) st.memories.push({ id: String(m.id), key: String(m.key ?? ""), kind: String(m.kind ?? ""), version: m.version ?? null });
      addRow(st, ev, { kind: "info", title: `Used ${ms.length} workspace memor${ms.length === 1 ? "y" : "ies"}`, detail: clip(ms.map((m) => m.key).join(", "), 200), status: "ok" });
      return;
    }
    case "memory_decision":
      addRow(st, ev, { kind: "info", title: `Memory ${p.action ?? "decision"}: ${p.outcome ?? ""}`.trim(), detail: clip(String(p.key ?? ""), 200), status: "ok" });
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

function label(node) {
  const s = String(node ?? "node").replace(/[_-]+/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
}

// True when the event is rendered as something other than the generic fallback row.
export function isHandled(ev) {
  const st = newState();
  applyEvent(st, { ...ev, seq: 1 });
  return st.rows.length > 0 && st.rows.every((r) => r.kind !== "unknown");
}

// ---------- stepper ----------

export function phaseStates(st, status) {
  const cur = st.phase;
  const curIdx = PHASES.findIndex((p) => p.id === cur);
  const ended = TERMINAL.includes(status) || st.finished;
  return PHASES.map((p, i) => {
    let state = "todo";
    if (ended) state = st.seen.includes(p.id) ? "done" : p.id === "clarify" ? "skipped" : status === "succeeded" ? "skipped" : "todo";
    else if (p.id === cur) state = PAUSED.includes(status) ? "paused" : "active";
    else if (curIdx > i) state = st.seen.includes(p.id) ? "done" : "skipped";
    if (ended && status !== "succeeded" && status !== "partial" && p.id === cur) state = status === "cancelled" || status === "failed" ? "failed" : "done";
    return { ...p, state };
  });
}

// ---------- markdown ----------

const SAFE_URL = /^(https?:\/\/|mailto:|artifact:|#)/i;
export function safeUrl(u) {
  return SAFE_URL.test(String(u).trim()) ? String(u).trim() : null;
}

// The run's Langfuse trace link: http(s) only (no javascript:, data:, mailto:), else null.
export function traceHref(u) {
  if (typeof u !== "string") return null;
  const t = u.trim();
  return /^https?:\/\/[^\s<>"'`]+$/i.test(t) ? t : null;
}

const INLINE = /(`[^`\n]+`)|(\*\*[^*\n]+\*\*)|(__[^_\n]+__)|(\*[^*\s][^*\n]*\*)|(\[[^\]\n]+\]\([^)\s]+\))/g;

export function parseInline(text) {
  const out = [];
  let last = 0;
  for (const m of String(text).matchAll(INLINE)) {
    if (m.index > last) out.push({ t: "text", v: text.slice(last, m.index) });
    const s = m[0];
    if (m[1]) out.push({ t: "code", v: s.slice(1, -1) });
    else if (m[2] || m[3]) out.push({ t: "strong", c: parseInline(s.slice(2, -2)) });
    else if (m[4]) out.push({ t: "em", c: parseInline(s.slice(1, -1)) });
    else {
      const k = s.indexOf("](");
      const href = safeUrl(s.slice(k + 2, -1));
      const kids = parseInline(s.slice(1, k));
      out.push(href ? { t: "link", href, c: kids } : { t: "em", c: kids });
    }
    last = m.index + s.length;
  }
  if (last < text.length) out.push({ t: "text", v: text.slice(last) });
  return out;
}

const splitRow = (l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
const isDivider = (l) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(l);

export function parseMarkdown(md) {
  const lines = String(md ?? "").replace(/\r\n?/g, "\n").split("\n");
  const blocks = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    const fence = line.match(/^```\s*([\w-]*)/);
    if (fence) {
      const buf = [];
      i++;
      while (i < lines.length && !/^```/.test(lines[i])) buf.push(lines[i++]);
      i++;
      blocks.push({ t: "code", lang: fence[1], v: buf.join("\n") });
      continue;
    }
    const h = line.match(/^(#{1,4})\s+(.*)$/);
    if (h) { blocks.push({ t: "h", n: h[1].length, c: parseInline(h[2]) }); i++; continue; }
    if (/^\s*([-*_])\s*\1\s*\1[\s\-*_]*$/.test(line)) { blocks.push({ t: "hr" }); i++; continue; }
    if (line.includes("|") && i + 1 < lines.length && isDivider(lines[i + 1])) {
      const head = splitRow(line);
      const align = splitRow(lines[i + 1]).map((c) => (/^:-+:$/.test(c) ? "center" : /-:$/.test(c) ? "right" : "left"));
      const rows = [];
      i += 2;
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) rows.push(splitRow(lines[i++]));
      blocks.push({ t: "table", head: head.map(parseInline), align, rows: rows.map((r) => r.map(parseInline)) });
      continue;
    }
    if (/^\s*>/.test(line)) {
      const buf = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) buf.push(lines[i++].replace(/^\s*>\s?/, ""));
      blocks.push({ t: "quote", c: parseInline(buf.join(" ")) });
      continue;
    }
    const li = line.match(/^\s*([-*+]|\d+[.)])\s+(.*)$/);
    if (li) {
      const ordered = /\d/.test(li[1]);
      const items = [];
      while (i < lines.length) {
        const m = lines[i].match(/^\s*([-*+]|\d+[.)])\s+(.*)$/);
        if (!m) break;
        items.push(parseInline(m[2]));
        i++;
      }
      blocks.push({ t: "list", ordered, items });
      continue;
    }
    const buf = [];
    while (i < lines.length && lines[i].trim() && !/^(#{1,4}\s|```|\s*>|\s*([-*+]|\d+[.)])\s)/.test(lines[i])
      && !(lines[i].includes("|") && i + 1 < lines.length && isDivider(lines[i + 1]))) buf.push(lines[i++]);
    blocks.push({ t: "p", c: parseInline(buf.join(" ")) });
  }
  return blocks;
}

// AST -> DOM. `doc` is a Document (injected so this stays testable).
export function inlineToDOM(doc, nodes, parent, opts = {}) {
  const steps = opts.stepArtifacts ?? {};
  for (const n of nodes) {
    if (n.t === "text") parent.append(doc.createTextNode(n.v));
    else if (n.t === "code") {
      // Real reports name artifacts as `art-<hex>` in code spans: make them open the preview.
      // With `stepArtifacts`, a plan step id (`s1`) links to the artifact that step produced.
      const aid = ART_ID.test(n.v) ? n.v : Object.hasOwn(steps, n.v) ? steps[n.v] : null;
      const e = doc.createElement(aid ? "a" : "code");
      e.textContent = n.v;
      if (aid) { e.href = "#"; e.dataset.artifact = aid; e.className = "artifact-ref"; if (aid !== n.v) e.title = `Result ${aid}`; }
      parent.append(e);
    }
    else if (n.t === "strong" || n.t === "em") { const e = doc.createElement(n.t); inlineToDOM(doc, n.c, e, opts); parent.append(e); }
    else if (n.t === "link") {
      const e = doc.createElement("a");
      if (n.href.startsWith("artifact:")) { e.href = "#"; e.dataset.artifact = n.href.slice(9); }
      else { e.href = n.href; e.rel = "noopener noreferrer"; if (/^https?:/i.test(n.href)) e.target = "_blank"; }
      inlineToDOM(doc, n.c, e, opts);
      parent.append(e);
    }
  }
}

// Paragraph / list item content. With `opts.evidence`, each sentence that cites an artifact is
// wrapped in <span class="claim" data-artifacts data-figures> so the console can open the cited
// preview and highlight the rows that hold the sentence's figures.
function blockInline(doc, nodes, parent, opts) {
  if (!opts.evidence) { inlineToDOM(doc, nodes, parent, opts); return; }
  const segs = splitSentences(nodes);
  segs.forEach((seg, i) => {
    const ids = citationsOf(seg, opts.stepArtifacts);
    let host = parent;
    if (ids.length) {
      host = doc.createElement("span");
      host.className = "claim";
      host.dataset.artifacts = ids.join(" ");
      host.dataset.figures = JSON.stringify(numbersOf(seg));
      host.title = "Show the evidence for this statement";
      parent.append(host);
    }
    inlineToDOM(doc, seg, host, opts);
    if (i < segs.length - 1) parent.append(doc.createTextNode(" "));
  });
}

export function markdownToDOM(doc, md, { onCode, evidence = false, stepArtifacts = {} } = {}) {
  const opts = { evidence, stepArtifacts };
  const root = doc.createElement("div");
  root.className = "md";
  for (const b of parseMarkdown(md)) {
    if (b.t === "h") { const e = doc.createElement(`h${Math.min(b.n + 1, 5)}`); inlineToDOM(doc, b.c, e, opts); root.append(e); }
    else if (b.t === "p") { const e = doc.createElement("p"); blockInline(doc, b.c, e, opts); root.append(e); }
    else if (b.t === "hr") root.append(doc.createElement("hr"));
    else if (b.t === "quote") { const e = doc.createElement("blockquote"); inlineToDOM(doc, b.c, e, opts); root.append(e); }
    else if (b.t === "list") {
      const e = doc.createElement(b.ordered ? "ol" : "ul");
      for (const it of b.items) { const l = doc.createElement("li"); blockInline(doc, it, l, opts); e.append(l); }
      root.append(e);
    } else if (b.t === "code") {
      root.append(onCode ? onCode(b.v, b.lang) : plainCode(doc, b.v));
    } else if (b.t === "table") {
      const wrap = doc.createElement("div");
      wrap.className = "table-wrap";
      const t = doc.createElement("table");
      const thead = doc.createElement("thead");
      const hr = doc.createElement("tr");
      b.head.forEach((c, k) => { const th = doc.createElement("th"); th.scope = "col"; th.dataset.align = b.align[k] || "left"; inlineToDOM(doc, c, th, opts); hr.append(th); });
      thead.append(hr);
      const tbody = doc.createElement("tbody");
      for (const r of b.rows) {
        const tr = doc.createElement("tr");
        r.forEach((c, k) => { const td = doc.createElement("td"); td.dataset.align = b.align[k] || "left"; inlineToDOM(doc, c, td, opts); tr.append(td); });
        tbody.append(tr);
      }
      t.append(thead, tbody);
      wrap.append(t);
      root.append(wrap);
    }
  }
  return root;
}

function plainCode(doc, text) {
  const pre = doc.createElement("pre");
  const code = doc.createElement("code");
  code.textContent = text;
  pre.append(code);
  return pre;
}

// ---------- SQL highlighting (token list; the DOM layer wraps spans with textContent) ----------

const SQL_KW = new Set(("select from where group by order having limit join left right inner outer full cross on as and or not in is null " +
  "case when then else end distinct union all with over partition between like ilike asc desc count sum avg min max round cast date_trunc extract interval").split(" "));

export function tokenizeSql(sql) {
  const out = [];
  const re = /(--[^\n]*)|('(?:[^']|'')*')|(\b\d+(?:\.\d+)?\b)|([A-Za-z_][A-Za-z0-9_]*)|(\s+)|(.)/gs;
  for (const m of String(sql).matchAll(re)) {
    if (m[1]) out.push(["c", m[1]]);
    else if (m[2]) out.push(["s", m[2]]);
    else if (m[3]) out.push(["n", m[3]]);
    else if (m[4]) out.push([SQL_KW.has(m[4].toLowerCase()) ? "k" : "", m[4]]);
    else out.push(["", m[0]]);
  }
  return out;
}

// ---------- run options / answers ----------

// POST /runs/{id}/answer takes one string. One question: the chosen option label (or free text).
// Several: one "<question id>: <answer>" line each.
export function composeAnswer(questions, picks) {
  const parts = questions.map((q) => {
    const pick = picks[q.id] ?? {};
    const text = (pick.text ?? "").trim();
    // The API parses an option id ("b"), or free text; labels are not matched.
    const optionId = (q.options ?? []).find((o) => o.id === pick.option)?.id ?? (q.options ?? []).find((o) => o.id === q.default)?.id ?? "";
    return { id: q.id, text: text || optionId };
  });
  return parts.length === 1 ? parts[0].text : parts.map((p) => `${p.id}: ${p.text}`).join("\n");
}
