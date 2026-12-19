// GENERATED from web/contract.json by src/api/contractTypes.ts. Do not edit by hand:
// change the contract and run `npm test -- -u`. `contract.test.ts` fails when this file drifts.

export const RUN_STATUSES = ["pending", "running", "paused", "cancelling", "cancelled", "succeeded", "failed", "partial"] as const;
export const TERMINAL_STATUSES = ["succeeded", "failed", "partial", "cancelled"] as const;
export const EVENT_TYPES = ["node_start", "node_end", "llm_call", "tool_call", "tool_result", "checkpoint", "cancel_requested", "cancelled", "error"] as const;
export const AGENT_STATUSES = ["pending", "running", "succeeded", "failed", "cancelled", "budget_exhausted"] as const;
export type RunStatus = (typeof RUN_STATUSES)[number];
export type EventType = (typeof EVENT_TYPES)[number];
export type AgentStatus = (typeof AGENT_STATUSES)[number];
export const SSE_EVENT_NAME = "run_event";
export const SSE_END_EVENT_NAME = "end";

export interface RunAccepted {
  run_id: string;
  status: "pending" | "running" | "paused" | "cancelling" | "cancelled" | "succeeded" | "failed" | "partial";
  created: boolean;
  links: Record<string, unknown>;
}

export interface RunView {
  run_id: string;
  objective: string;
  status: "pending" | "running" | "paused" | "cancelling" | "cancelled" | "succeeded" | "failed" | "partial";
  phase: string | null;
  budgets_used: Record<string, unknown> | null;
  last_seq: number;
  question: string | null;
  report: string | null;
  report_kind: string | null;
  error: string | null;
  artifact_count: number;
  trace_url: string | null;
}

export interface BudgetsUsed {
  steps: number;
  tokens: number;
  elapsed_s: number;
  retries_total: number;
}

export interface CancelResponse {
  run_id: string;
  status: "pending" | "running" | "paused" | "cancelling" | "cancelled" | "succeeded" | "failed" | "partial";
}

export interface Event {
  seq: number;
  ts: string;
  event_type: "node_start" | "node_end" | "llm_call" | "tool_call" | "tool_result" | "checkpoint" | "cancel_requested" | "cancelled" | "error";
  node: string | null;
  payload: Record<string, unknown>;
  payload_truncated: boolean;
  input_tokens: number | null;
  output_tokens: number | null;
  duration_ms: number | null;
  agent_run_id: string | null;
}

export interface EventsPage {
  run_id: string;
  status: "pending" | "running" | "paused" | "cancelling" | "cancelled" | "succeeded" | "failed" | "partial";
  events: Event[];
  next_after: number;
  done: boolean;
}

export interface SseEnd {
  status: "pending" | "running" | "paused" | "cancelling" | "cancelled" | "succeeded" | "failed" | "partial";
  reason: string;
  last_seq: number;
}

export interface AgentList {
  run_id: string;
  agents: Agent[];
}

export interface Agent {
  id: string;
  parent_id: string | null;
  role: string;
  status: string;
  brief_summary: string | null;
  result_summary: string | null;
  budget: {
    max_tokens: number | null;
    max_steps: number | null;
    max_sql_calls: number | null;
  };
  usage: {
    tokens: number;
    steps: number;
    sql_calls: number;
  };
  started_at: string | null;
  finished_at: string | null;
  findings_count: number;
  error: string | null;
}

export interface ArtifactList {
  run_id: string;
  artifacts: ArtifactSummary[];
}

export interface ArtifactSummary {
  artifact_id: string;
  row_count: number | null;
  truncated: boolean | null;
  tables: string[];
}

export interface ArtifactDetail {
  artifact_id: string;
  run_id: string;
  row_count: number;
  truncated: boolean;
  sql: string;
  tables: string[];
  elapsed_ms: number;
  preview: {
    columns: string[];
    rows: unknown[][];
    preview_rows: number;
    preview_truncated: boolean;
  };
}

export interface ErrorBody {
  error: {
    code: string;
    message: string;
  };
}

export interface ClarificationAskedPayload {
  kind: "clarification_asked";
  questions: Array<{
    id: string;
    text: string;
    options: Array<{
      id: string;
      label: string;
    }>;
    default: string;
  }>;
}
