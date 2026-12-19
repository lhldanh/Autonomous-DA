// A scripted backend with the same surface and the same JSON shapes as the real API
// (web/contract.json). Runs live in this tab only.
import { synthesizeAgents } from "../lib/agents";
import type { Loose } from "../lib/loose";
import {
  ApiError,
  type Agent,
  type ArtifactDetail,
  type ArtifactSummary,
  type CancelResponse,
  type Client,
  type End,
  type RunAccepted,
  type RunEvent,
  type RunView,
  type SubscribeOptions,
} from "../api/types";
import { pickFixture, type Fixture, type ScriptEvent, type ScriptStep } from "./fixture";

const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x)) as T;
const STOPPED = ["succeeded", "failed", "partial", "cancelled"];

interface Listener {
  onEvent: SubscribeOptions["onEvent"];
  onState: SubscribeOptions["onState"];
  onEnd: (end: End) => void;
}

interface MockRun {
  id: string;
  objective: string;
  fixture: Fixture;
  script: ScriptStep[];
  cursor: number;
  events: RunEvent[];
  listeners: Set<Listener>;
  status: string;
  timer: ReturnType<typeof setTimeout> | undefined;
  answerSummary: string | null;
  created: string;
}

export function createMock({ speed = 1 }: { speed?: number } = {}): Client {
  const runs = new Map<string, MockRun>();
  let counter = 0;
  const gap = (ev: ScriptEvent): number => Math.max(60, Math.min(900, (ev.duration_ms ?? 200) * 0.18)) * speed;

  const asked = (run: MockRun): Loose => run.events.findLast((e) => (e.payload as Loose)?.kind === "clarification_asked")?.payload;

  // Same text the real API puts in `question` (dataworker/clarify/node.py render_questions).
  function questionText(run: MockRun): string {
    const qs: Loose[] = asked(run)?.questions ?? [];
    return qs.map((q) => [`${q.id}: ${q.text}`, ...q.options.map((o: Loose) => `  ${o.id}) ${o.label}${o.id === q.default ? " [default]" : ""}`)].join("\n")).join("\n");
  }

  function notifyEnd(run: MockRun): void {
    const end: End = { status: run.status, reason: run.status, last_seq: run.events.length };
    run.listeners.forEach((l) => l.onEnd(end));
    run.listeners.clear();
  }

  function step(run: MockRun): void {
    clearTimeout(run.timer);
    if (STOPPED.includes(run.status) || run.status === "paused") return;
    const raw = run.script[run.cursor];
    if (!raw) { run.status = run.fixture.status; notifyEnd(run); return; }
    if ("pause" in raw && raw.pause) {
      run.cursor += 1;
      run.status = "paused";
      notifyEnd(run);
      return;
    }
    const scripted = raw as ScriptEvent;
    run.timer = setTimeout(() => {
      if (run.status === "cancelling") { finishCancel(run); return; }
      run.cursor += 1;
      emit(run, scripted);
      step(run);
    }, gap(scripted));
  }

  // Optional `answer` fills the "{{answer}}" placeholders of the clarification_resolved event.
  function emit(run: MockRun, raw: Pick<ScriptEvent, "event_type" | "node" | "payload"> & Partial<ScriptEvent>): RunEvent {
    const ev: RunEvent = {
      seq: run.events.length + 1, ts: new Date().toISOString(), event_type: raw.event_type as RunEvent["event_type"], node: raw.node ?? null,
      payload: JSON.parse(JSON.stringify(raw.payload ?? {}).replaceAll("{{answer}}", () => JSON.stringify(run.answerSummary ?? "").slice(1, -1))) as Record<string, unknown>,
      payload_truncated: false, input_tokens: raw.input_tokens ?? null, output_tokens: raw.output_tokens ?? null,
      duration_ms: raw.duration_ms ?? null, agent_run_id: raw.agent ?? null,
    };
    run.events.push(ev);
    run.listeners.forEach((l) => l.onEvent(ev));
    return ev;
  }

  function finishCancel(run: MockRun): void {
    run.status = "cancelled";
    emit(run, { event_type: "cancelled", node: "pipeline", payload: {} });
    notifyEnd(run);
  }

  const find = (id: string): MockRun => {
    const r = runs.get(id);
    if (!r) throw new ApiError("no such run", { code: "run_not_found", status: 404 });
    return r;
  };

  const view = (run: MockRun): RunView => {
    const rep = [...run.events].reverse().find((e) => (e.payload as Loose)?.kind === "final_report");
    const done = ["succeeded", "partial"].includes(run.status);
    const nodes = run.events.filter((e) => e.event_type === "node_start");
    const first = run.events[0]?.ts, last = run.events.at(-1)?.ts;
    return {
      run_id: run.id, objective: run.objective, status: run.status as RunView["status"],
      phase: nodes.at(-1)?.node ?? null,
      budgets_used: {
        steps: nodes.length,
        tokens: run.events.reduce((n, e) => n + (e.input_tokens ?? 0) + (e.output_tokens ?? 0), 0),
        elapsed_s: first && last ? Math.max(0, (Date.parse(last) - Date.parse(first)) / 1000) : 0,
        retries_total: run.events.filter((e) => (e.payload as Loose)?.kind === "repair_attempt").length,
      },
      created_at: run.created, started_at: run.created, finished_at: STOPPED.includes(run.status) ? last ?? run.created : null,
      last_seq: run.events.length,
      question: run.status === "paused" ? questionText(run) : null,
      report: rep && done ? ((rep.payload as Loose).markdown as string) : null,
      report_kind: rep && done ? ((rep.payload as Loose).report_kind as string) : null,
      error: null,
      trace_url: null,
      artifact_count: new Set(run.events.map((e) => (e.payload as Loose)?.artifact_id).filter(Boolean)).size,
    };
  };

  const links = (id: string): Record<string, string> => ({ self: `/runs/${id}`, events: `/runs/${id}/events`, artifacts: `/runs/${id}/artifacts` });

  return {
    kind: "mock",
    label: "Mock backend",
    async createRun(objective): Promise<RunAccepted> {
      const fixture = pickFixture(objective);
      const id = `run_mock${(++counter).toString(36)}${Math.random().toString(36).slice(2, 6)}`;
      const run: MockRun = { id, objective: String(objective), fixture, script: fixture.events, cursor: 0, events: [], listeners: new Set(), status: "running", timer: undefined, answerSummary: null, created: new Date().toISOString() };
      runs.set(id, run);
      setTimeout(() => step(run), 250 * speed);
      return { run_id: id, status: "running", created: true, links: links(id) };
    },
    async getRun(id) { return view(find(id)); },
    async cancel(id): Promise<CancelResponse> {
      const run = find(id);
      if (STOPPED.includes(run.status)) return { run_id: id, status: run.status as CancelResponse["status"] };
      emit(run, { event_type: "cancel_requested", node: "pipeline", payload: {} });
      if (run.status === "paused") finishCancel(run);
      else run.status = "cancelling";
      return { run_id: id, status: run.status as CancelResponse["status"] };
    },
    async answer(id, answer): Promise<CancelResponse> {
      const run = find(id);
      if (run.status !== "paused") throw new ApiError("the run is not waiting for an answer", { code: "not_waiting_for_answer", status: 409 });
      const text = String(answer).trim();
      const q = asked(run)?.questions?.[0];
      const opt = q?.options.find((o: Loose) => o.id === text.replace(/^q1\s*[:=]\s*/i, "").trim().toLowerCase());
      run.answerSummary = opt ? `${q.term} = ${opt.metric ?? opt.id}` : text;
      run.status = "running";
      step(run);
      return { run_id: id, status: "running" };
    },
    async resume(): Promise<CancelResponse> {
      throw new ApiError("a mock run cannot be resumed", { code: "not_resumable", status: 409 });
    },
    // Same shape as GET /runs/{id}/agents; derived from the tagged events emitted so far.
    async agents(id): Promise<Agent[]> { return synthesizeAgents(find(id).events); },
    async artifacts(id): Promise<ArtifactSummary[]> {
      const run = find(id);
      const seen = new Set(run.events.map((e) => (e.payload as Loose)?.artifact_id).filter(Boolean));
      return Object.values(run.fixture.artifacts).filter((a) => seen.has(a.artifact_id))
        .map((a) => ({ artifact_id: a.artifact_id, row_count: a.row_count, truncated: false, tables: [...a.tables] }));
    },
    async artifact(id, aid): Promise<ArtifactDetail> {
      const run = find(id);
      const a = run.fixture.artifacts[aid];
      if (!a) throw new ApiError("no such artifact in this run", { code: "artifact_not_found", status: 404 });
      return clone({
        artifact_id: a.artifact_id, run_id: run.id, row_count: a.row_count, truncated: false, sql: a.sql, tables: a.tables, elapsed_ms: a.elapsed_ms,
        preview: { columns: a.columns, rows: a.rows, preview_rows: a.rows.length, preview_truncated: false },
      });
    },
    subscribe(id, { after = 0, onEvent, onState, onEnd = () => {} }) {
      const run = find(id);
      const l: Listener = { onEvent, onState, onEnd };
      run.events.filter((e) => e.seq > after).forEach(onEvent);
      onState("live");
      if (STOPPED.includes(run.status) || run.status === "paused") setTimeout(() => l.onEnd({ status: run.status, reason: run.status, last_seq: run.events.length }), 0);
      else run.listeners.add(l);
      return { close() { run.listeners.delete(l); } };
    },
  };
}
