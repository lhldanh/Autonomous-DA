// Pure logic of the memory review page. No DOM here.
export const MEMORY_STATUSES = ["candidate", "approved", "stale", "rejected", "superseded"] as const;
export const MEMORY_KINDS = ["metric_definition", "schema_fact", "data_quirk", "user_preference", "query_pattern", "caveat"] as const;

const LABEL: Record<string, string> = { candidate: "Candidate", approved: "Approved", stale: "Stale", rejected: "Rejected", superseded: "Superseded" };
export const statusLabel = (s: unknown): string => LABEL[String(s)] ?? String(s ?? "unknown");

export interface MemoryEvidence {
  kind: string;
  id: string;
  run_id?: string | null;
}

export interface MemoryItem {
  id: string;
  key: string;
  kind: string;
  content: string;
  status: string;
  version: number;
  confidence: number;
  hit_count: number;
  status_reason?: string | null;
  source_run_id?: string | null;
  source_agent_run_id?: string | null;
  dataset_hash?: string | null;
  evidence?: MemoryEvidence[];
}

export interface MemoryPage {
  items: MemoryItem[];
  total: number;
  limit: number;
  offset: number;
}

// Which review actions the API accepts for a status (mirrors MemoryManager's transitions).
export function actionsFor(status: string): { approve: boolean; reject: boolean; edit: boolean; remove: boolean } {
  return {
    approve: status === "candidate" || status === "stale",
    reject: status === "candidate" || status === "stale",
    edit: status === "candidate" || status === "approved",
    remove: true,
  };
}

export interface MemoryFilters {
  status?: string;
  kind?: string;
  text?: string;
  limit?: number;
  offset?: number;
}

// Query string for GET /memory. Empty filters are left out; limit/offset are clamped.
export function listQuery({ status = "", kind = "", text = "", limit = 50, offset = 0 }: MemoryFilters = {}): string {
  const p = new URLSearchParams();
  if ((MEMORY_STATUSES as readonly string[]).includes(status)) p.set("status", status);
  if (kind) p.set("kind", kind);
  if (String(text).trim()) p.set("text", String(text).trim().slice(0, 200));
  p.set("limit", String(Math.min(100, Math.max(1, Math.floor(Number(limit)) || 50))));
  p.set("offset", String(Math.max(0, Math.floor(Number(offset)) || 0)));
  return p.toString();
}

// "Where did this come from": the run (trace link), the agent run, and the evidence refs.
export function provenance(m: MemoryItem) {
  const runs = new Set<string>();
  if (m.source_run_id) runs.add(m.source_run_id);
  return {
    runId: m.source_run_id ?? null,
    agentRunId: m.source_agent_run_id ?? null,
    evidence: (m.evidence ?? []).map((e) => ({ kind: e.kind, id: e.id, runId: e.run_id })),
    datasetHash: m.dataset_hash ?? null,
    version: m.version,
    runIds: [...runs, ...(m.evidence ?? []).map((e) => e.run_id).filter((r): r is string => Boolean(r))].filter((r, i, a) => a.indexOf(r) === i),
  };
}

// Human text for the API errors the page can meet.
export function memoryErrorText(code: string): string | null {
  return ({
    memory_admin_disabled: "Memory review is not enabled on this server (MEMORY_ADMIN_TOKEN is unset).",
    demo_replay_only: "This is a read-only replay demo: memory review is switched off.",
    unauthorized: "That admin token was not accepted.",
    rate_limited: "Too many requests. Wait a moment and try again.",
    memory_unavailable: "No memory store is configured on this server.",
    illegal_transition: "That change is not allowed for this memory's status.",
    memory_conflict: "Another memory already holds this key.",
    memory_not_found: "That memory no longer exists.",
  } as Record<string, string>)[code] ?? null;
}

// Codes where retyping a token cannot help.
export const NEEDS_TOKEN = new Set(["unauthorized"]);
export const MEMORY_OFF = new Set(["memory_admin_disabled", "demo_replay_only", "memory_unavailable"]);
