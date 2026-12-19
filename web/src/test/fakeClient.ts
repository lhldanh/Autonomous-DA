// A scripted `Client` for tests: every call is a vi.fn, and `emit` pushes events to whoever subscribed.
import { vi, type Mock } from "vitest";
import type { Client, RunEvent, RunView, SubscribeOptions } from "../api/types";
import type { Loose } from "../lib/loose";

export function runView(over: Partial<RunView> = {}): RunView {
  return { run_id: "run_t1", objective: "Test objective", status: "running", phase: null, budgets_used: null, last_seq: 0, question: null, report: null, report_kind: null, error: null, artifact_count: 0, trace_url: null, ...over };
}

export function event(seq: number, event_type: string, payload: Loose = {}, extra: Loose = {}): RunEvent {
  return { seq, ts: "2026-01-01T00:00:00Z", event_type, node: "x", phase: null, agent_run_id: null, duration_ms: null, payload, ...extra } as RunEvent;
}

export interface Fake {
  client: Client;
  calls: { [K in keyof Client]?: Mock };
  subs: SubscribeOptions[];
  emit(e: RunEvent): void;
  end(status: string, lastSeq?: number): void;
  state(s: "live" | "polling" | "reconnecting" | "disconnected"): void;
}

export function fakeClient(over: Partial<Client> & { run?: RunView } = {}): Fake {
  const subs: SubscribeOptions[] = [];
  const { run, ...rest } = over;
  const base = run ?? runView();
  const client = {
    kind: "live",
    label: "http://fake.test",
    createRun: vi.fn(async () => ({ run_id: "run_new", status: "running" })),
    getRun: vi.fn(async () => base),
    cancel: vi.fn(async () => ({ run_id: base.run_id, status: "cancelling" })),
    answer: vi.fn(async () => ({ run_id: base.run_id, status: "running" })),
    resume: vi.fn(async () => ({ run_id: base.run_id, status: "running" })),
    agents: vi.fn(async () => []),
    artifacts: vi.fn(async () => []),
    artifact: vi.fn(async () => { throw new Error("no artifact"); }),
    subscribe: vi.fn((_id: string, opts: SubscribeOptions) => { subs.push(opts); opts.onState("live"); return { close() {} }; }),
    ...rest,
  } as unknown as Client;
  return {
    client,
    calls: client as unknown as Fake["calls"],
    subs,
    emit: (e) => subs.forEach((s) => s.onEvent(e)),
    end: (status, lastSeq = 0) => subs.forEach((s) => s.onEnd?.({ run_id: base.run_id, status, last_seq: lastSeq } as Loose)),
    state: (st) => subs.forEach((s) => s.onState(st)),
  };
}
