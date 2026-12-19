// Pure helpers for the trace viewer: agent rows (GET /runs/{id}/agents, or derived from events
// tagged with `agent_run_id`) -> tree, gantt bars, budget bars. Rules mirror
// dataworker/api/agent_tree.py (replay sessions get their tree from there).
import type { Agent, RunEvent } from "../api/types";
import type { Loose } from "./loose";

export const AGENT_TERMINAL: readonly string[] = ["succeeded", "failed", "cancelled", "budget_exhausted"];
export const KIND_FAN_OUT_STARTED = "fan_out_started";
export const KIND_COLLECTED = "fan_out_collected";
export const KIND_STARTED = "investigator_started";
export const KIND_FINISHED = "investigator_finished";
export const AGENT_KINDS: readonly string[] = [KIND_FAN_OUT_STARTED, KIND_COLLECTED, KIND_STARTED, KIND_FINISHED];

export type Tone = "plain" | "running" | "ok" | "error" | "retry";

// status -> [chip tone, label]; tones are the console's chip variants.
export const AGENT_STATUS: Record<string, [Tone, string]> = {
  pending: ["plain", "Pending"], running: ["running", "Running"], succeeded: ["ok", "Done"],
  failed: ["error", "Failed"], cancelled: ["error", "Cancelled"], budget_exhausted: ["retry", "Budget used up"],
};

const MAX_AGENTS = 200;
const ms = (ts: unknown): number | null => { const n = Date.parse(String(ts)); return Number.isFinite(n) ? n : null; };
const int = (v: unknown): number | null => (Number.isInteger(v) ? (v as number) : null);

type TaggedEvent = Pick<RunEvent, "seq" | "ts" | "event_type" | "payload" | "input_tokens" | "output_tokens"> & { agent_run_id?: string | null };

// ---------- derive agent rows from tagged events ----------

// Same shape as one entry of GET /runs/{id}/agents. `events` may be unordered and incomplete.
export function synthesizeAgents(events: TaggedEvent[] | undefined): Agent[] {
  const tagged = [...(events ?? [])].filter((e) => e && e.agent_run_id).sort((a, b) => a.seq - b.seq);
  if (!tagged.length) return [];
  const order: string[] = [];
  const by = new Map<string, TaggedEvent[]>();
  let orchestrator: string | null = null;
  const declared: string[] = [];
  for (const e of tagged) {
    const aid = e.agent_run_id as string;
    if (!by.has(aid)) { by.set(aid, []); order.push(aid); }
    by.get(aid)?.push(e);
    const p: Loose = e.payload ?? {};
    if ((p.kind === KIND_FAN_OUT_STARTED || p.kind === KIND_COLLECTED) && orchestrator == null) orchestrator = aid;
    if (p.kind === KIND_FAN_OUT_STARTED && Array.isArray(p.agent_run_ids)) declared.push(...p.agent_run_ids.map(String));
    if ((p.kind === KIND_STARTED || p.kind === KIND_FINISHED) && typeof p.agent_run_id === "string") declared.push(p.agent_run_id);
  }
  const ids = [...new Set([...(orchestrator ? [orchestrator] : []), ...order, ...declared])].slice(0, MAX_AGENTS);
  return ids.map((id) => synthOne(id, by.get(id) ?? [], orchestrator));
}

function synthOne(id: string, mine: TaggedEvent[], orchestrator: string | null): Agent {
  const isOrch = id === orchestrator;
  let started: Loose = null, finished: Loose = null, collected = false;
  let startedAt: string | null = mine.length ? mine[0].ts : null, finishedAt: string | null = null;
  for (const e of mine) {
    const p: Loose = e.payload ?? {};
    if (p.kind === KIND_STARTED) { started = p; startedAt = e.ts; }
    else if (p.kind === KIND_FINISHED) { finished = p; finishedAt = e.ts; }
    else if (p.kind === KIND_COLLECTED) { collected = true; finishedAt = e.ts; }
    else if (p.kind === KIND_FAN_OUT_STARTED) collected = false; // a later pass started again
  }
  let tokens = mine.reduce((n, e) => n + (e.input_tokens ?? 0) + (e.output_tokens ?? 0), 0);
  if (finished && int(finished.tokens) != null) tokens = Math.max(tokens, finished.tokens);
  const steps = mine.filter((e) => e.event_type === "llm_call").length;
  const sqlCalls = mine.filter((e) => e.event_type === "tool_call" && (e.payload as Loose)?.tool === "run_sql").length;
  let status = "pending";
  if (isOrch) status = collected ? "succeeded" : "running";
  else if (finished) status = String(finished.status || "succeeded");
  else if (started || mine.length) status = "running";
  const b: Loose = started?.budget && typeof started.budget === "object" ? started.budget : {};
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

export interface AgentNode {
  id: string;
  parentId: string | null;
  role: string;
  status: string;
  brief: string;
  result: string;
  budget: { tokens: number | null; steps: number | null; sqlCalls: number | null };
  usage: { tokens: number; steps: number; sqlCalls: number };
  startMs: number | null;
  endMs: number | null;
  findings: number;
  error: string;
  children: AgentNode[];
  orphan: boolean;
  depth: number;
  retryOf: string | null;
  retriedBy: string | null;
  durationMs: number | null;
}

export interface AgentTree {
  roots: AgentNode[];
  byId: Map<string, AgentNode>;
  list: AgentNode[];
  startMs: number | null;
  endMs: number | null;
  maxParallel: number;
}

type MergedRow = Agent & { _derived?: boolean; _api?: boolean };

// `api`: rows from GET /runs/{id}/agents (may be empty or stale), `events`: every event seen so
// far (only tagged ones matter). Events fill what the API lacks and win when they show a finished
// agent the API still lists as running.
export function buildAgentTree(api: Agent[] | undefined, events: TaggedEvent[] | undefined, { nowMs = null, runActive = false }: { nowMs?: number | null; runActive?: boolean } = {}): AgentTree {
  const derived = synthesizeAgents(events);
  const rows = new Map<string, MergedRow>();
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
  const byId = new Map<string, AgentNode>();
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
  const roots: AgentNode[] = [];
  for (const node of byId.values()) {
    const parent = node.parentId != null ? byId.get(node.parentId) : null;
    if (parent && !reaches(byId, parent, node.id)) parent.children.push(node);
    else { node.orphan = node.parentId != null; roots.push(node); }
  }
  const sortKids = (arr: AgentNode[]): AgentNode[] => arr.sort((a, b) => (a.startMs ?? Infinity) - (b.startMs ?? Infinity));
  const list: AgentNode[] = [];
  const walk = (node: AgentNode, depth: number): void => { node.depth = depth; list.push(node); sortKids(node.children).forEach((c) => walk(c, depth + 1)); };
  sortKids(roots).forEach((r) => walk(r, 0));
  // The same plan step run again under the same parent is a retry of the earlier attempt.
  const lastOf = new Map<string, AgentNode>();
  for (const a of [...list].sort((x, y) => (x.startMs ?? Infinity) - (y.startMs ?? Infinity))) {
    if (!a.brief || a.role === "orchestrator") continue;
    const key = `${a.parentId ?? ""}|${a.brief}`;
    const prev = lastOf.get(key);
    if (prev) { a.retryOf = prev.id; prev.retriedBy = a.id; }
    lastOf.set(key, a);
  }
  const starts = list.map((x) => x.startMs).filter((x): x is number => x != null);
  const startMs = starts.length ? Math.min(...starts) : null;
  const ends = list.map((x) => (x.startMs == null ? null : x.endMs ?? Math.max(ref, x.startMs))).filter((x): x is number => x != null);
  return { roots, byId, list, startMs, endMs: ends.length ? Math.max(...ends) : null, maxParallel: maxParallel(list, ref) };
}

// True when walking up from `from` reaches `id` (a parent cycle).
function reaches(byId: Map<string, AgentNode>, from: AgentNode, id: string): boolean {
  const seen = new Set<string>();
  for (let cur: AgentNode | undefined = from; cur && !seen.has(cur.id); cur = cur.parentId != null ? byId.get(cur.parentId) : undefined) {
    if (cur.id === id) return true;
    seen.add(cur.id);
  }
  return false;
}

// Largest number of investigators (or other non-root agents) running at the same moment.
export function maxParallel(list: AgentNode[], nowMs = 0): number {
  const marks: Array<[number, number]> = [];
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
export function visibleNodes(roots: AgentNode[], collapsed: Set<string>): AgentNode[] {
  const out: AgentNode[] = [];
  const walk = (n: AgentNode): void => { out.push(n); if (!collapsed.has(n.id)) n.children.forEach(walk); };
  roots.forEach(walk);
  return out;
}

// ---------- gantt strip ----------

export interface Bar {
  id: string; depth: number; role: string; status: string; label: string; short: string;
  left: number; width: number; startMs: number; endMs: number; running: boolean;
}

// One bar per agent with a start: left/width in percent of the whole span (min width 0.8%).
export function timelineBars(tree: AgentTree, nowMs: number | null = null): Bar[] {
  const { list, startMs, endMs } = tree;
  if (startMs == null || endMs == null) return [];
  const span = Math.max(1, endMs - startMs);
  const now = nowMs ?? endMs;
  return list.filter((a) => a.startMs != null).map((a) => {
    const start = a.startMs as number;
    const end = a.endMs ?? Math.max(now, start);
    const left = ((start - startMs) / span) * 100;
    const width = Math.max(0.8, ((end - start) / span) * 100);
    return { id: a.id, depth: a.depth, role: a.role, status: a.status, label: agentLabel(a), short: agentShort(a), left: Math.min(left, 100 - 0.8), width: Math.min(width, 100 - Math.min(left, 100 - 0.8)), startMs: start, endMs: end, running: a.endMs == null };
  });
}

export function fmtOffset(msVal: number): string {
  const s = msVal / 1000;
  if (s < 10) return `${s.toFixed(1)} s`;
  if (s < 60) return `${Math.round(s)} s`;
  return `${Math.floor(s / 60)} m ${Math.round(s % 60)} s`;
}

// Ticks for the strip's axis: [{pct, label}] from 0 to the full span.
export function axisTicks(spanMs: number, count = 4): Array<{ pct: number; label: string }> {
  const span = Math.max(0, spanMs);
  return Array.from({ length: count + 1 }, (_, i) => ({ pct: (i / count) * 100, label: fmtOffset((span * i) / count) }));
}

// ---------- labels and budgets ----------

export const shortId = (id: unknown): string => String(id ?? "").replace(/^ar_/, "").slice(0, 8);

export function agentLabel(a: Pick<AgentNode, "role" | "brief" | "id">): string {
  const step = /^Plan step (\S+)/.exec(a.brief ?? "");
  if (a.role === "orchestrator") return "Orchestrator";
  const role = a.role ? a.role.charAt(0).toUpperCase() + a.role.slice(1) : "Agent";
  return step ? `${role} · step ${step[1]}` : `${role} · ${shortId(a.id)}`;
}

// Compact name for the gantt rows: "Orchestrator", "Step s1", "Step s3 retry".
export function agentShort(a: Pick<AgentNode, "role" | "brief" | "id" | "retryOf">): string {
  if (a.role === "orchestrator") return "Orchestrator";
  const step = /^Plan step (\S+)/.exec(a.brief ?? "");
  return `${step ? `Step ${step[1]}` : shortId(a.id)}${a.retryOf ? " retry" : ""}`;
}

export interface BudgetBar {
  key: string; label: string; used: number; max: number; frac: number; over: boolean;
}

// Budget bars for the caps the agent has: frac in 0..1.
export function budgetBars(a: Pick<AgentNode, "usage" | "budget">): BudgetBar[] {
  const defs: Array<[string, string, number, number | null]> = [
    ["tokens", "Tokens", a.usage.tokens, a.budget.tokens], ["steps", "Steps", a.usage.steps, a.budget.steps], ["sqlCalls", "SQL calls", a.usage.sqlCalls, a.budget.sqlCalls]];
  return defs.filter((d): d is [string, string, number, number] => d[3] != null && d[3] > 0)
    .map(([key, label, used, max]) => ({ key, label, used, max, frac: Math.min(1, used / max), over: used >= max }));
}

// Sum over the whole tree (orchestrator usage already includes its children in the real runtime,
// so totals sum investigators when there are any, else everything).
export function totals(tree: AgentTree): { agents: number; tokens: number; failed: number; findings: number } {
  const kids = tree.list.filter((a) => a.role !== "orchestrator");
  const base = kids.length ? kids : tree.list;
  return {
    agents: tree.list.length,
    tokens: base.reduce((n, a) => n + a.usage.tokens, 0),
    failed: tree.list.filter((a) => a.status === "failed").length,
    findings: kids.reduce((n, a) => n + a.findings, 0),
  };
}
