// Pure helpers for the trace viewer: agent rows (GET /runs/{id}/agents, or derived from events
// tagged with `agent_run_id`) -> tree, gantt bars, budget bars. No DOM and no network, so
// `node --test` can load it. Rules mirror dataworker/api/agent_tree.py (replay sessions get their
// tree from there); both read docs/orchestrator-fanout.md event kinds.

export const AGENT_TERMINAL = ["succeeded", "failed", "cancelled", "budget_exhausted"];
export const KIND_FAN_OUT_STARTED = "fan_out_started";
export const KIND_COLLECTED = "fan_out_collected";
export const KIND_STARTED = "investigator_started";
export const KIND_FINISHED = "investigator_finished";
export const AGENT_KINDS = [KIND_FAN_OUT_STARTED, KIND_COLLECTED, KIND_STARTED, KIND_FINISHED];

// status -> [chip tone, label]; tones are the console's chip variants.
export const AGENT_STATUS = {
  pending: ["plain", "Pending"], running: ["running", "Running"], succeeded: ["ok", "Done"],
  failed: ["error", "Failed"], cancelled: ["error", "Cancelled"], budget_exhausted: ["retry", "Budget used up"],
};

const MAX_AGENTS = 200;
const ms = (ts) => { const n = Date.parse(ts); return Number.isFinite(n) ? n : null; };
const int = (v) => (Number.isInteger(v) ? v : null);

// ---------- derive agent rows from tagged events ----------

// Same shape as one entry of GET /runs/{id}/agents. `events` may be unordered and incomplete.
export function synthesizeAgents(events) {
  const tagged = [...(events ?? [])].filter((e) => e && e.agent_run_id).sort((a, b) => a.seq - b.seq);
  if (!tagged.length) return [];
  const order = [];
  const by = new Map();
  let orchestrator = null;
  const declared = [];
  for (const e of tagged) {
    if (!by.has(e.agent_run_id)) { by.set(e.agent_run_id, []); order.push(e.agent_run_id); }
    by.get(e.agent_run_id).push(e);
    const p = e.payload ?? {};
    if ((p.kind === KIND_FAN_OUT_STARTED || p.kind === KIND_COLLECTED) && orchestrator == null) orchestrator = e.agent_run_id;
    if (p.kind === KIND_FAN_OUT_STARTED && Array.isArray(p.agent_run_ids)) declared.push(...p.agent_run_ids.map(String));
    if ((p.kind === KIND_STARTED || p.kind === KIND_FINISHED) && typeof p.agent_run_id === "string") declared.push(p.agent_run_id);
  }
  const ids = [...new Set([...(orchestrator ? [orchestrator] : []), ...order, ...declared])].slice(0, MAX_AGENTS);
  return ids.map((id) => synthOne(id, by.get(id) ?? [], orchestrator));
}

function synthOne(id, mine, orchestrator) {
  const isOrch = id === orchestrator;
  let started = null, finished = null, collected = false;
  let startedAt = mine.length ? mine[0].ts : null, finishedAt = null;
  for (const e of mine) {
    const p = e.payload ?? {};
    if (p.kind === KIND_STARTED) { started = p; startedAt = e.ts; }
    else if (p.kind === KIND_FINISHED) { finished = p; finishedAt = e.ts; }
    else if (p.kind === KIND_COLLECTED) { collected = true; finishedAt = e.ts; }
    else if (p.kind === KIND_FAN_OUT_STARTED) collected = false; // a later pass started again
  }
  let tokens = mine.reduce((n, e) => n + (e.input_tokens ?? 0) + (e.output_tokens ?? 0), 0);
  if (finished && int(finished.tokens) != null) tokens = Math.max(tokens, finished.tokens);
  const steps = mine.filter((e) => e.event_type === "llm_call").length;
  const sqlCalls = mine.filter((e) => e.event_type === "tool_call" && e.payload?.tool === "run_sql").length;
  let status = "pending";
  if (isOrch) status = collected ? "succeeded" : "running";
  else if (finished) status = String(finished.status || "succeeded");
  else if (started || mine.length) status = "running";
  const b = started?.budget && typeof started.budget === "object" ? started.budget : {};
  const stepId = started?.step_id ?? finished?.step_id ?? null;
  const done = status !== "pending" && status !== "running";
  return {
    id, parent_id: isOrch || orchestrator == null ? null : orchestrator,
    role: isOrch ? "orchestrator" : "investigator", status,
    brief_summary: stepId ? `Plan step ${stepId}` : null, result_summary: null,
    budget: { max_tokens: int(b.max_tokens), max_steps: int(b.max_steps), max_sql_calls: int(b.max_sql_calls) },
    usage: { tokens, steps, sql_calls: sqlCalls },
    started_at: startedAt, finished_at: done ? finishedAt : null,
    findings_count: int(finished?.findings) ?? 0, error: finished?.error ? String(finished.error) : null,
  };
}

// ---------- tree ----------

// `api`: rows from GET /runs/{id}/agents (may be empty or stale), `events`: every event seen so
// far (only tagged ones matter). Events fill what the API lacks and win when they show a finished
// agent the API still lists as running. Returns {roots, byId, list, startMs, endMs, maxParallel}.
export function buildAgentTree(api, events, { nowMs = null, runActive = false } = {}) {
  const derived = synthesizeAgents(events);
  const rows = new Map();
  for (const d of derived) rows.set(d.id, { ...d, _derived: true });
  for (const a of api ?? []) {
    if (!a || typeof a.id !== "string") continue;
    const d = rows.get(a.id);
    if (!d) { rows.set(a.id, { ...a, _api: true }); continue; }
    const apiDone = AGENT_TERMINAL.includes(a.status);
    const evDone = AGENT_TERMINAL.includes(d.status);
    rows.set(a.id, {
      ...d, ...a, _api: true,
      status: !apiDone && evDone ? d.status : a.status,
      brief_summary: a.brief_summary ?? d.brief_summary,
      usage: { tokens: Math.max(a.usage?.tokens ?? 0, d.usage.tokens), steps: Math.max(a.usage?.steps ?? 0, d.usage.steps), sql_calls: Math.max(a.usage?.sql_calls ?? 0, d.usage.sql_calls) },
      budget: { ...d.budget, ...Object.fromEntries(Object.entries(a.budget ?? {}).filter(([, v]) => v != null)) },
      started_at: a.started_at ?? d.started_at,
      finished_at: a.finished_at ?? (!apiDone && evDone ? d.finished_at : null),
      error: a.error ?? d.error,
      findings_count: Math.max(a.findings_count ?? 0, d.findings_count ?? 0),
    });
  }
  // Events alone cannot tell that a later fan-out pass is coming: while the run is live, an
  // orchestrator known only from events stays running.
  if (runActive) for (const r of rows.values()) if (r.role === "orchestrator" && !r._api && r.status === "succeeded") { r.status = "running"; r.finished_at = null; }
  const ref = nowMs ?? Math.max(0, ...(events ?? []).map((e) => ms(e.ts) ?? 0), ...[...rows.values()].map((r) => ms(r.finished_at) ?? ms(r.started_at) ?? 0));
  const byId = new Map();
  let n = 0;
  for (const r of rows.values()) {
    if (n++ >= MAX_AGENTS) break;
    const startMs = ms(r.started_at);
    const endMs = AGENT_TERMINAL.includes(r.status) ? ms(r.finished_at) ?? startMs : null;
    byId.set(r.id, {
      id: r.id, parentId: r.parent_id ?? null, role: r.role, status: r.status, brief: r.brief_summary ?? "", result: r.result_summary ?? "",
      budget: { tokens: r.budget?.max_tokens ?? null, steps: r.budget?.max_steps ?? null, sqlCalls: r.budget?.max_sql_calls ?? null },
      usage: { tokens: r.usage?.tokens ?? 0, steps: r.usage?.steps ?? 0, sqlCalls: r.usage?.sql_calls ?? 0 },
      startMs, endMs, findings: r.findings_count ?? 0, error: r.error ?? "", children: [], orphan: false, depth: 0, retryOf: null, retriedBy: null,
      durationMs: startMs == null ? null : Math.max(0, (endMs ?? Math.max(ref, startMs)) - startMs),
    });
  }
  const roots = [];
  for (const node of byId.values()) {
    const parent = node.parentId != null ? byId.get(node.parentId) : null;
    if (parent && !reaches(byId, parent, node.id)) parent.children.push(node);
    else { node.orphan = node.parentId != null; roots.push(node); }
  }
  const sortKids = (arr) => arr.sort((a, b) => (a.startMs ?? Infinity) - (b.startMs ?? Infinity));
  const list = [];
  const walk = (node, depth) => { node.depth = depth; list.push(node); sortKids(node.children).forEach((c) => walk(c, depth + 1)); };
  sortKids(roots).forEach((r) => walk(r, 0));
  // The same plan step run again under the same parent is a retry of the earlier attempt.
  const lastOf = new Map();
  for (const a of [...list].sort((x, y) => (x.startMs ?? Infinity) - (y.startMs ?? Infinity))) {
    if (!a.brief || a.role === "orchestrator") continue;
    const key = `${a.parentId ?? ""}|${a.brief}`;
    const prev = lastOf.get(key);
    if (prev) { a.retryOf = prev.id; prev.retriedBy = a.id; }
    lastOf.set(key, a);
  }
  const starts = list.map((x) => x.startMs).filter((x) => x != null);
  const startMs = starts.length ? Math.min(...starts) : null;
  const ends = list.map((x) => (x.startMs == null ? null : x.endMs ?? Math.max(ref, x.startMs))).filter((x) => x != null);
  return { roots, byId, list, startMs, endMs: ends.length ? Math.max(...ends) : null, maxParallel: maxParallel(list, ref) };
}

// True when walking up from `from` reaches `id` (a parent cycle).
function reaches(byId, from, id) {
  const seen = new Set();
  for (let cur = from; cur && !seen.has(cur.id); cur = byId.get(cur.parentId)) {
    if (cur.id === id) return true;
    seen.add(cur.id);
  }
  return false;
}

// Largest number of investigators (or other non-root agents) running at the same moment.
export function maxParallel(list, nowMs = 0) {
  const marks = [];
  for (const a of list) {
    if (a.startMs == null || a.role === "orchestrator") continue;
    marks.push([a.startMs, 1], [a.endMs ?? Math.max(nowMs, a.startMs), -1]);
  }
  marks.sort((x, y) => x[0] - y[0] || x[1] - y[1]); // an end at t closes before a start at t opens
  let cur = 0, best = 0;
  for (const [, d] of marks) { cur += d; best = Math.max(best, cur); }
  return best;
}

// Rows that are visible given the collapsed set (for arrow-key navigation).
export function visibleNodes(roots, collapsed) {
  const out = [];
  const walk = (n) => { out.push(n); if (!collapsed.has(n.id)) n.children.forEach(walk); };
  roots.forEach(walk);
  return out;
}

// ---------- gantt strip ----------

// One bar per agent with a start: left/width in percent of the whole span (min width 0.8%).
export function timelineBars(tree, nowMs = null) {
  const { list, startMs, endMs } = tree;
  if (startMs == null || endMs == null) return [];
  const span = Math.max(1, endMs - startMs);
  const now = nowMs ?? endMs;
  return list.filter((a) => a.startMs != null).map((a) => {
    const end = a.endMs ?? Math.max(now, a.startMs);
    const left = ((a.startMs - startMs) / span) * 100;
    const width = Math.max(0.8, ((end - a.startMs) / span) * 100);
    return { id: a.id, depth: a.depth, role: a.role, status: a.status, label: agentLabel(a), short: agentShort(a), left: Math.min(left, 100 - 0.8), width: Math.min(width, 100 - Math.min(left, 100 - 0.8)), startMs: a.startMs, endMs: end, running: a.endMs == null };
  });
}

// Ticks for the strip's axis: [{pct, label}] from 0 to the full span.
export function axisTicks(spanMs, count = 4) {
  const span = Math.max(0, spanMs);
  return Array.from({ length: count + 1 }, (_, i) => ({ pct: (i / count) * 100, label: fmtOffset((span * i) / count) }));
}

export function fmtOffset(msVal) {
  const s = msVal / 1000;
  if (s < 10) return `${s.toFixed(1)} s`;
  if (s < 60) return `${Math.round(s)} s`;
  return `${Math.floor(s / 60)} m ${Math.round(s % 60)} s`;
}

// ---------- labels and budgets ----------

export function agentLabel(a) {
  const step = /^Plan step (\S+)/.exec(a.brief ?? "");
  if (a.role === "orchestrator") return "Orchestrator";
  const role = a.role ? a.role.charAt(0).toUpperCase() + a.role.slice(1) : "Agent";
  return step ? `${role} · step ${step[1]}` : `${role} · ${shortId(a.id)}`;
}

// Compact name for the gantt rows: "Orchestrator", "Step s1", "Step s3 retry".
export function agentShort(a) {
  if (a.role === "orchestrator") return "Orchestrator";
  const step = /^Plan step (\S+)/.exec(a.brief ?? "");
  return `${step ? `Step ${step[1]}` : shortId(a.id)}${a.retryOf ? " retry" : ""}`;
}

export const shortId = (id) => String(id ?? "").replace(/^ar_/, "").slice(0, 8);

// Budget bars for the caps the agent has: [{key, label, used, max, frac, over}] with frac in 0..1.
export function budgetBars(a) {
  const defs = [["tokens", "Tokens", a.usage.tokens, a.budget.tokens], ["steps", "Steps", a.usage.steps, a.budget.steps], ["sqlCalls", "SQL calls", a.usage.sqlCalls, a.budget.sqlCalls]];
  return defs.filter(([, , , max]) => max != null && max > 0)
    .map(([key, label, used, max]) => ({ key, label, used, max, frac: Math.min(1, used / max), over: used >= max }));
}

// Sum over the whole tree (orchestrator usage already includes its children in the real runtime,
// so totals sum investigators when there are any, else everything).
export function totals(tree) {
  const kids = tree.list.filter((a) => a.role !== "orchestrator");
  const base = kids.length ? kids : tree.list;
  return {
    agents: tree.list.length,
    tokens: base.reduce((n, a) => n + a.usage.tokens, 0),
    failed: tree.list.filter((a) => a.status === "failed").length,
    findings: kids.reduce((n, a) => n + a.findings, 0),
  };
}
