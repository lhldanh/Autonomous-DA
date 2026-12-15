// The only module that talks to the backend. Adapt the paths or shapes here if the API moves.
//   POST /runs {objective, options}        -> 202 {run_id}
//   GET  /runs/{id}                        -> {run_id, status, phase, report?, budgets?, clarification?}
//   GET  /runs/{id}/events  (SSE)          -> data: JSON run_event, `id:` = seq; ?after=<seq> JSON polling fallback
//   POST /runs/{id}/cancel | /answer {answer}
//   GET  /runs/{id}/artifacts, /artifacts/{artifact_id}
//   errors                                 -> {error:{code,message}}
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

  return {
    kind: "live",
    label: root || location.origin,
    createRun: (objective, options = {}) => http("POST", "/runs", { objective, options }),
    getRun: (id) => http("GET", `/runs/${encodeURIComponent(id)}`),
    cancel: (id) => http("POST", `/runs/${encodeURIComponent(id)}/cancel`),
    answer: (id, answer) => http("POST", `/runs/${encodeURIComponent(id)}/answer`, { answer }),
    artifacts: async (id) => {
      const d = await http("GET", `/runs/${encodeURIComponent(id)}/artifacts`);
      return Array.isArray(d) ? d : d?.artifacts ?? [];
    },
    artifact: (id, aid) => http("GET", `/runs/${encodeURIComponent(id)}/artifacts/${encodeURIComponent(aid)}`),

    // Streams events after `after`. EventSource resumes by itself with Last-Event-ID; if the
    // browser gives up (CLOSED) we fall back to polling `?after=<seq>`. Returns {close()}.
    subscribe(id, { after = 0, onEvent, onState }) {
      let last = after;
      let es = null;
      let timer = null;
      let closed = false;
      const emit = (ev) => {
        if (ev && typeof ev.seq === "number" && ev.seq > last) { last = ev.seq; onEvent(ev); }
      };
      const url = () => `${root}/runs/${encodeURIComponent(id)}/events`;
      const poll = async () => {
        if (closed) return;
        try {
          const res = await fetch(`${url()}?after=${last}`, { headers: { Accept: "application/json" } });
          if (!res.ok) throw new Error(String(res.status));
          const d = await res.json();
          (Array.isArray(d) ? d : d.events ?? []).forEach(emit);
          onState("polling");
        } catch { onState("disconnected"); }
        if (!closed) timer = setTimeout(poll, POLL_MS);
      };
      const open = () => {
        if (typeof EventSource === "undefined") { poll(); return; }
        es = new EventSource(`${url()}?after=${last}`);
        es.onopen = () => onState("live");
        const handle = (m) => { try { emit(JSON.parse(m.data)); } catch { /* keep-alive or garbage */ } };
        es.onmessage = handle;
        // Servers may name events by type: listen to those too (seq de-duplicates).
        for (const t of ["node_start", "node_end", "llm_call", "tool_call", "tool_result", "checkpoint", "cancel_requested", "cancelled", "error"]) es.addEventListener(t, handle);
        es.onerror = () => {
          if (closed) return;
          if (es.readyState === 2) { es.close(); onState("polling"); poll(); } else onState("reconnecting");
        };
      };
      open();
      return { close() { closed = true; es?.close(); clearTimeout(timer); } };
    },
  };
}
