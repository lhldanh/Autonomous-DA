// The only module that talks to the backend. Shapes: docs/api.md, checked in web/contract.json.
//   POST /runs {objective, options?}   -> 202 {run_id, status, created, links}
//   GET  /runs/{id}                    -> run view
//   GET  /runs/{id}/events (SSE)       -> `event: run_event` frames (id = seq, data = event), then
//                                         `event: end` {status, reason, last_seq} when the run is
//                                         finished or paused for an answer. EventSource resumes with
//                                         Last-Event-ID by itself.
//   GET  /runs/{id}/events?after=N     -> JSON {run_id, status, events, next_after, done}
//   POST /runs/{id}/cancel | /answer {answer} | /resume
//   GET  /runs/{id}/agents | /artifacts | /artifacts/{aid}
//   GET/POST/DELETE /datasources       -> uploaded data sources (only when the server enables them)
//   GET/PATCH/DELETE /memory, POST /memory/{id}/approve|reject -> memory review (admin token)
//   GET/POST /demo/runs                -> replay demo catalog and sessions (DEMO_REPLAY_ONLY=1)
//   errors                             -> {error: {code, message}}
import { createMock } from "../mock/mock";
import type { MemoryPage } from "../lib/memory";
import { SSE_END_EVENT_NAME, SSE_EVENT_NAME } from "./contract.gen";
import {
  ApiError,
  type Agent,
  type ArtifactDetail,
  type ArtifactSummary,
  type CancelResponse,
  type Client,
  type DatasourceApi,
  type DemoApi,
  type End,
  type EventsPage,
  type MemoryApi,
  type RunAccepted,
  type RunEvent,
  type RunOptions,
  type RunView,
  type SubscribeOptions,
  type Subscription,
} from "./types";

export { ApiError };

export const POLL_MS = 1500;

interface HttpOptions {
  json?: unknown;
  body?: BodyInit;
  headers?: Record<string, string>;
}

export interface ClientOptions {
  base?: string;
  mock?: boolean;
  speed?: number;
}

export function createClient({ base = "", mock = false, speed = 1 }: ClientOptions = {}): Client {
  if (mock) return createMock({ speed });
  const root = String(base || "").replace(/\/+$/, "");
  const where = (): string => root || window.location.origin;

  async function request<T>(method: string, path: string, { json, body, headers = {} }: HttpOptions = {}): Promise<T> {
    const h: Record<string, string> = { Accept: "application/json", ...headers };
    if (json !== undefined) h["Content-Type"] = "application/json";
    let res: Response;
    try {
      res = await fetch(root + path, { method, headers: h, body: json !== undefined ? JSON.stringify(json) : body });
    } catch {
      throw new ApiError(`Cannot reach the API at ${where()}. Is the server running and is CORS allowed?`, { code: "unreachable" });
    }
    let data: unknown = null;
    try { data = await res.json(); } catch { /* empty body */ }
    if (!res.ok) {
      const e = (data as { error?: { code?: string; message?: string } } | null)?.error;
      throw new ApiError(e?.message || `Request failed (HTTP ${res.status})`, { code: e?.code || "http_error", status: res.status });
    }
    return data as T;
  }

  const enc = encodeURIComponent;

  // A token kept for this tab only (sessionStorage), sent as a header on every call of that API.
  function tokenStore(key: string, header: string) {
    const get = (): string => { try { return sessionStorage.getItem(key) || ""; } catch { return ""; } };
    return {
      headers: (): Record<string, string> => (get() ? { [header]: get() } : {}),
      has: (): boolean => Boolean(get()),
      set: (t: string): void => { try { if (t) sessionStorage.setItem(key, t); else sessionStorage.removeItem(key); } catch { /* storage blocked */ } },
    };
  }

  const dsTok = tokenStore("dw-datasources-token", "X-Datasources-Token");
  const datasources: DatasourceApi = {
    list: () => request("GET", "/datasources", { headers: dsTok.headers() }),
    connectLive: (name, connection) => request("POST", "/datasources/live", { json: { name, connection }, headers: dsTok.headers() }),
    relationships: (id) => request("GET", `/datasources/${enc(id)}/relationships`, { headers: dsTok.headers() }),
    decide: (id, key, decision) => request("POST", `/datasources/${enc(id)}/relationships`, { json: { key, decision }, headers: dsTok.headers() }),
    upload: (file) => { const f = new FormData(); f.append("file", file, file.name); return request("POST", "/datasources", { body: f, headers: dsTok.headers() }); },
    remove: (id) => request("DELETE", `/datasources/${enc(id)}`, { headers: dsTok.headers() }),
    hasToken: dsTok.has,
    setToken: dsTok.set,
  };

  // Memory review (/memory). `X-Memory-Admin-Token` is kept for this tab only (sessionStorage).
  const memTok = tokenStore("dw-memory-token", "X-Memory-Admin-Token");
  const memory: MemoryApi = {
    list: (query) => request<MemoryPage>("GET", `/memory?${query}`, { headers: memTok.headers() }),
    get: (id) => request("GET", `/memory/${enc(id)}`, { headers: memTok.headers() }),
    approve: (id) => request("POST", `/memory/${enc(id)}/approve`, { headers: memTok.headers() }),
    reject: (id) => request("POST", `/memory/${enc(id)}/reject`, { headers: memTok.headers() }),
    edit: (id, content) => request("PATCH", `/memory/${enc(id)}`, { json: { content }, headers: memTok.headers() }),
    remove: (id) => request("DELETE", `/memory/${enc(id)}`, { headers: memTok.headers() }),
    hasToken: memTok.has,
    setToken: memTok.set,
  };

  // Replay-only demo (docs/replay.md): a curated catalog instead of free-text questions.
  const demo: DemoApi = {
    catalog: () => request("GET", "/demo/runs"),
    start: (fixtureId, speed) => request("POST", "/demo/runs", { json: { fixture_id: fixtureId, speed } }),
    pause: (id) => request("POST", `/demo/runs/${enc(id)}/pause`),
    resume: (id) => request("POST", `/demo/runs/${enc(id)}/resume`),
  };

  // Streams run events. Calls onEvent(event) once per seq (replays are dropped), onState(
  // "live" | "reconnecting" | "polling" | "disconnected") and, when the server sends its `end`
  // frame (finished, or paused for an answer), onEnd({status, reason, last_seq}) and stops: call
  // subscribe again after answering. Without EventSource (or if the browser gives up) it polls
  // `?after=<seq>`.
  function subscribe(id: string, { after = 0, onEvent, onState, onEnd = () => {} }: SubscribeOptions): Subscription {
    let last = after;
    let es: EventSource | null = null;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let closed = false;
    const emit = (ev: RunEvent): void => {
      if (ev && typeof ev.seq === "number" && ev.seq > last) { last = ev.seq; onEvent(ev); }
    };
    const finish = (end: End): void => { if (closed) return; closed = true; es?.close(); clearTimeout(timer); onEnd(end); };
    const url = `${root}/runs/${enc(id)}/events`;
    const poll = async (): Promise<void> => {
      if (closed) return;
      let done: End | null = null;
      try {
        const res = await fetch(`${url}?after=${last}`, { headers: { Accept: "application/json" } });
        if (!res.ok) throw new Error(String(res.status));
        const page = (await res.json()) as EventsPage;
        (page.events ?? []).forEach(emit);
        if (page.done) done = { status: page.status, reason: page.status, last_seq: page.next_after };
        onState("polling");
      } catch { onState("disconnected"); }
      if (done) finish(done);
      else if (!closed) timer = setTimeout(poll, POLL_MS);
    };
    if (typeof EventSource === "undefined") void poll();
    else {
      // No `?after=`: with it the API answers JSON. Events already shown are dropped by seq.
      const source = new EventSource(url);
      es = source;
      source.onopen = () => onState("live");
      source.addEventListener(SSE_EVENT_NAME, (m) => { try { emit(JSON.parse((m as MessageEvent<string>).data) as RunEvent); } catch { /* ignore a bad frame */ } });
      source.addEventListener(SSE_END_EVENT_NAME, (m) => {
        let end = {} as End;
        try { end = JSON.parse((m as MessageEvent<string>).data) as End; } catch { /* keep the empty end */ }
        finish(end);
      });
      source.onerror = () => {
        if (closed) return;
        if (source.readyState === 2) { source.close(); onState("polling"); void poll(); } else onState("reconnecting");
      };
    }
    return { close() { closed = true; es?.close(); clearTimeout(timer); } };
  }

  return {
    kind: "live",
    label: root || window.location.origin,
    datasources,
    memory,
    demo,
    createRun: (objective: string, options: RunOptions = {}) => request<RunAccepted>("POST", "/runs", { json: { objective, options } }),
    getRun: (id) => request<RunView>("GET", `/runs/${enc(id)}`),
    cancel: (id) => request<CancelResponse>("POST", `/runs/${enc(id)}/cancel`),
    answer: (id, answer) => request<CancelResponse>("POST", `/runs/${enc(id)}/answer`, { json: { answer } }),
    resume: (id) => request<CancelResponse>("POST", `/runs/${enc(id)}/resume`),
    agents: async (id) => (await request<{ agents: Agent[] }>("GET", `/runs/${enc(id)}/agents`)).agents,
    artifacts: async (id) => (await request<{ artifacts: ArtifactSummary[] }>("GET", `/runs/${enc(id)}/artifacts`)).artifacts,
    artifact: (id, aid) => request<ArtifactDetail>("GET", `/runs/${enc(id)}/artifacts/${enc(aid)}`),
    subscribe,
  };
}
