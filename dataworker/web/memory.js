// Pure logic of the memory review page (ADA-321). No DOM here: node tests cover it.
export const MEMORY_STATUSES = ["candidate", "approved", "stale", "rejected", "superseded"];

const LABEL = { candidate: "Candidate", approved: "Approved", stale: "Stale", rejected: "Rejected", superseded: "Superseded" };
export const statusLabel = (s) => LABEL[s] ?? String(s ?? "unknown");

// Which review actions the API accepts for a status (mirrors MemoryManager's transitions).
export function actionsFor(status) {
  return {
    approve: status === "candidate" || status === "stale",
    reject: status === "candidate" || status === "stale",
    edit: status === "candidate" || status === "approved",
    remove: true,
  };
}

// Query string for GET /memory. Empty filters are left out; limit/offset are clamped.
export function listQuery({ status = "", kind = "", text = "", limit = 50, offset = 0 } = {}) {
  const p = new URLSearchParams();
  if (MEMORY_STATUSES.includes(status)) p.set("status", status);
  if (kind) p.set("kind", kind);
  if (String(text).trim()) p.set("text", String(text).trim().slice(0, 200));
  p.set("limit", String(Math.min(100, Math.max(1, Math.floor(Number(limit)) || 50))));
  p.set("offset", String(Math.max(0, Math.floor(Number(offset)) || 0)));
  return p.toString();
}

// "Where did this come from": the run (trace link), the agent run, and the evidence refs.
export function provenance(m) {
  const runs = new Set();
  if (m.source_run_id) runs.add(m.source_run_id);
  return {
    runId: m.source_run_id ?? null,
    agentRunId: m.source_agent_run_id ?? null,
    evidence: (m.evidence ?? []).map((e) => ({ kind: e.kind, id: e.id, runId: e.run_id })),
    datasetHash: m.dataset_hash ?? null,
    version: m.version,
    runIds: [...runs, ...(m.evidence ?? []).map((e) => e.run_id).filter(Boolean)].filter((r, i, a) => a.indexOf(r) === i),
  };
}

export const runHref = (runId) => `#/run/${encodeURIComponent(runId)}`;
export const memoryHref = (id) => `#/memory/${encodeURIComponent(id)}`;

// Human text for the API errors the page can meet.
export function memoryErrorText(code) {
  return {
    memory_admin_disabled: "Memory review is not enabled on this server (MEMORY_ADMIN_TOKEN is unset).",
    demo_replay_only: "This is a read-only replay demo: memory review is switched off.",
    unauthorized: "That admin token was not accepted.",
    rate_limited: "Too many requests. Wait a moment and try again.",
    memory_unavailable: "No memory store is configured on this server.",
    illegal_transition: "That change is not allowed for this memory's status.",
    memory_conflict: "Another memory already holds this key.",
    memory_not_found: "That memory no longer exists.",
  }[code] ?? null;
}

// Codes where retyping a token cannot help.
export const NEEDS_TOKEN = new Set(["unauthorized"]);
export const MEMORY_OFF = new Set(["memory_admin_disabled", "demo_replay_only", "memory_unavailable"]);
