// The only module that talks to the backend. Shapes: docs/api.md, checked in contract.json.
//   POST /runs {objective, options?}   -> 202 {run_id, status, created, links}
//   GET  /runs/{id}                    -> {run_id, objective, status, phase, budgets_used, last_seq,
//                                          question, report, report_kind, error, artifact_count, ...}
//   GET  /runs/{id}/events (SSE)       -> `event: run_event` frames (id = seq, data = event), then
//                                          `event: end` {status, reason, last_seq} when the run is
//                                          finished or paused for an answer. EventSource resumes with
//                                          Last-Event-ID by itself.
//   GET  /runs/{id}/events?after=N     -> JSON {run_id, status, events, next_after, done}
//   POST /runs/{id}/cancel | /answer {answer} | /resume
//   GET  /runs/{id}/agents             -> {run_id, agents: [{id, parent_id, role, status, brief_summary, budget, usage, ...}]}
//   GET  /runs/{id}/artifacts          -> {run_id, artifacts: [{artifact_id, row_count, truncated, tables}]}
//   GET  /runs/{id}/artifacts/{aid}    -> {artifact_id, run_id, row_count, truncated, sql, tables, elapsed_ms,
//                                          preview: {columns, rows, preview_rows, preview_truncated}}
//   GET/POST/DELETE /datasources       -> uploaded data sources (only when the server enables them)
//   GET/PATCH/DELETE /memory, POST /memory/{id}/approve|reject -> memory review (admin token)
//   errors                             -> {error: {code, message}}
import { createMock } from "./mock.js";
import { ApiError } from "./errors.js";

export { ApiError };

const POLL_MS = 1500;

export function createClient({ base = "", mock = false, speed = 1 } = {}) {
  if (mock) return createMock({ speed });
  const root = String(base || "").replace(/\/+$/, "");

  async function http(method, path, body) {
    let res;
    try {
      res = await fetch(root + path, {
        method,
        headers: body ? { "Content-Type": "application/json", Accept: "application/json" } : { Accept: "application/json" },
        body: body ? JSON.stringify(body) : undefined,
      });
    } catch {
      throw new ApiError(`Cannot reach the API at ${root || location.origin}. Is the server running and is CORS allowed?`, { code: "unreachable" });
    }
    let data = null;
    try { data = await res.json(); } catch { /* empty body */ }
    if (!res.ok) {
      const e = data?.error;
      throw new ApiError(e?.message || `Request failed (HTTP ${res.status})`, { code: e?.code || "http_error", status: res.status });
    }
    return data;
  }

  // Uploaded data sources. `X-Datasources-Token` is kept for this tab only (sessionStorage).
  const TOKEN_KEY = "dw-datasources-token";
  const dsToken = () => { try { return sessionStorage.getItem(TOKEN_KEY) || ""; } catch { return ""; } };
  async function dsHttp(method, path, form, json = false) {
    const headers = { Accept: "application/json" };
    if (json) headers["Content-Type"] = "application/json";
    if (dsToken()) headers["X-Datasources-Token"] = dsToken();
    let res;
    try { res = await fetch(root + path, { method, headers, body: form }); }
    catch { throw new ApiError(`Cannot reach the API at ${root || location.origin}.`, { code: "unreachable" }); }
    let data = null;
    try { data = await res.json(); } catch { /* 204 or empty */ }
    if (!res.ok) {
      const e = data?.error;
      throw new ApiError(e?.message || `Request failed (HTTP ${res.status})`, { code: e?.code || "http_error", status: res.status });
    }
    return data;
  }
  const dsJson = (method, path, json) => dsHttp(method, path, json, true);
  const datasources = {
    list: () => dsHttp("GET", "/datasources"), // {items, live_enabled}
    connectLive: (name, connection) => {
      const f = JSON.stringify({ name, connection });
      return dsJson("POST", "/datasources/live", f);
    },
    relationships: (id) => dsHttp("GET", `/datasources/${encodeURIComponent(id)}/relationships`),
    decide: (id, key, decision) => dsJson("POST", `/datasources/${encodeURIComponent(id)}/relationships`, JSON.stringify({ key, decision })),
    upload: (file) => { const f = new FormData(); f.append("file", file, file.name); return dsHttp("POST", "/datasources", f); },
    remove: (id) => dsHttp("DELETE", `/datasources/${encodeURIComponent(id)}`),
    hasToken: () => Boolean(dsToken()),
    setToken: (t) => { try { t ? sessionStorage.setItem(TOKEN_KEY, t) : sessionStorage.removeItem(TOKEN_KEY); } catch { /* storage blocked */ } },
  };

  // Memory review (/memory). `X-Memory-Admin-Token` is kept for this tab only (sessionStorage).
  const MEM_KEY = "dw-memory-token";
  const memToken = () => { try { return sessionStorage.getItem(MEM_KEY) || ""; } catch { return ""; } };
  async function memHttp(method, path, json) {
    const headers = { Accept: "application/json" };
    if (json !== undefined) headers["Content-Type"] = "application/json";
    if (memToken()) headers["X-Memory-Admin-Token"] = memToken();
    let res;
    try { res = await fetch(root + path, { method, headers, body: json === undefined ? undefined : JSON.stringify(json) }); }
    catch { throw new ApiError(`Cannot reach the API at ${root || location.origin}.`, { code: "unreachable" }); }
    let data = null;
    try { data = await res.json(); } catch { /* empty body */ }
    if (!res.ok) {
      const e = data?.error;
      throw new ApiError(e?.message || `Request failed (HTTP ${res.status})`, { code: e?.code || "http_error", status: res.status });
    }
    return data;
  }
  const mid = (id) => encodeURIComponent(id);
  const memory = {
    list: (query) => memHttp("GET", `/memory?${query}`), // {items, total, limit, offset}
    get: (id) => memHttp("GET", `/memory/${mid(id)}`), // {memory, history, evidence}
    approve: (id) => memHttp("POST", `/memory/${mid(id)}/approve`),
    reject: (id) => memHttp("POST", `/memory/${mid(id)}/reject`),
    edit: (id, content) => memHttp("PATCH", `/memory/${mid(id)}`, { content }),
    remove: (id) => memHttp("DELETE", `/memory/${mid(id)}`),
    hasToken: () => Boolean(memToken()),
    setToken: (t) => { try { t ? sessionStorage.setItem(MEM_KEY, t) : sessionStorage.removeItem(MEM_KEY); } catch { /* storage blocked */ } },
  };

  return {
    kind: "live",
    label: root || location.origin,
    datasources,
    memory,
    createRun: (objective, options = {}) => http("POST", "/runs", { objective, options }),
    getRun: (id) => http("GET", `/runs/${encodeURIComponent(id)}`),
    cancel: (id) => http("POST", `/runs/${encodeURIComponent(id)}/cancel`),
    answer: (id, answer) => http("POST", `/runs/${encodeURIComponent(id)}/answer`, { answer }),
    resume: (id) => http("POST", `/runs/${encodeURIComponent(id)}/resume`),
    agents: async (id) => (await http("GET", `/runs/${encodeURIComponent(id)}/agents`)).agents,
    artifacts: async (id) => (await http("GET", `/runs/${encodeURIComponent(id)}/artifacts`)).artifacts,
    artifact: (id, aid) => http("GET", `/runs/${encodeURIComponent(id)}/artifacts/${encodeURIComponent(aid)}`),

    // Streams run events. Calls onEvent(event) once per seq (replays are dropped), onState(
    // "live" | "reconnecting" | "polling" | "disconnected") and, when the server sends its `end`
    // frame (finished, or paused for an answer), onEnd({status, reason, last_seq}) and stops: call
    // subscribe again after answering. Without EventSource (or if the browser gives up) it polls
    // `?after=<seq>`. Returns {close()}.
    subscribe(id, { after = 0, onEvent, onState, onEnd = () => {} }) {
      let last = after;
      let es = null;
      let timer = null;
      let closed = false;
      const emit = (ev) => {
        if (ev && typeof ev.seq === "number" && ev.seq > last) { last = ev.seq; onEvent(ev); }
      };
      const finish = (end) => { if (closed) return; closed = true; es?.close(); clearTimeout(timer); onEnd(end); };
      const url = `${root}/runs/${encodeURIComponent(id)}/events`;
      const poll = async () => {
        if (closed) return;
        let done = null;
        try {
          const res = await fetch(`${url}?after=${last}`, { headers: { Accept: "application/json" } });
          if (!res.ok) throw new Error(String(res.status));
          const page = await res.json();
          (page.events ?? []).forEach(emit);
          if (page.done) done = { status: page.status, reason: page.status, last_seq: page.next_after };
          onState("polling");
        } catch { onState("disconnected"); }
        if (done) finish(done);
        else if (!closed) timer = setTimeout(poll, POLL_MS);
      };
      if (typeof EventSource === "undefined") poll();
      else {
        // No `?after=`: with it the API answers JSON. Events already shown are dropped by seq.
        es = new EventSource(url);
        es.onopen = () => onState("live");
        es.addEventListener("run_event", (m) => { try { emit(JSON.parse(m.data)); } catch { /* ignore a bad frame */ } });
        es.addEventListener("end", (m) => {
          let end = {};
          try { end = JSON.parse(m.data); } catch { /* keep the empty end */ }
          finish(end);
        });
        es.onerror = () => {
          if (closed) return;
          if (es.readyState === 2) { es.close(); onState("polling"); poll(); } else onState("reconnecting");
        };
      }
      return { close() { closed = true; es?.close(); clearTimeout(timer); } };
    },
  };
}
