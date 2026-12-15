// A scripted backend with the same surface as the live client. Runs live in this tab only.
import { pickFixture } from "./fixture.js";
import { ApiError } from "./errors.js";

const clone = (x) => JSON.parse(JSON.stringify(x));

export function createMock({ speed = 1 } = {}) {
  const runs = new Map();
  let counter = 0;
  const gap = (ev) => Math.max(60, Math.min(900, (ev.duration_ms ?? 200) * 0.18)) * speed;

  function step(run) {
    clearTimeout(run.timer);
    if (run.status === "cancelled" || run.status === "paused") return;
    const raw = run.script[run.cursor];
    if (!raw) { run.status = run.fixture.status; run.phase = "reflect"; run.listeners.forEach((l) => l.onState("live")); return; }
    if (raw.pause) {
      run.cursor += 1;
      run.status = "paused";
      return;
    }
    run.timer = setTimeout(() => {
      if (run.status === "cancelling") return finishCancel(run);
      run.cursor += 1;
      const ev = emit(run, raw);
      if (ev.node) run.phase = ev.node === "text2sql" || ev.node === "repair" ? "execute" : ev.node === "pipeline" ? run.phase : ev.node;
      step(run);
    }, gap(raw));
  }

  function emit(run, raw) {
    const ev = {
      seq: run.events.length + 1, ts: new Date().toISOString(), type: raw.type, node: raw.node, phase: null,
      payload: clone(raw.payload ?? {}), input_tokens: raw.input_tokens ?? null, output_tokens: raw.output_tokens ?? null,
      duration_ms: raw.duration_ms ?? null,
    };
    if (ev.payload.answer === "{{answer}}") ev.payload.answer = run.answer ?? "";
    run.events.push(ev);
    run.listeners.forEach((l) => l.onEvent(ev));
    return ev;
  }

  function finishCancel(run) {
    run.status = "cancelled";
    emit(run, { type: "cancelled", node: "pipeline", payload: {} });
  }

  const find = (id) => {
    const r = runs.get(id);
    if (!r) throw new ApiError("Run not found. Mock runs live only in this tab.", { code: "not_found", status: 404 });
    return r;
  };

  const view = (run) => {
    const rep = [...run.events].reverse().find((e) => e.payload?.kind === "final_report");
    const out = {
      run_id: run.id, objective: run.objective, status: run.status, phase: run.phase,
      budgets: { tokens_used: run.events.reduce((n, e) => n + (e.input_tokens ?? 0) + (e.output_tokens ?? 0), 0) },
    };
    if (run.status === "paused") out.clarification = clone(run.events.findLast((e) => e.payload?.kind === "clarification_requested")?.payload ?? {});
    if (rep && ["succeeded", "partial"].includes(run.status)) out.report = { kind: rep.payload.report_kind, markdown: rep.payload.markdown };
    return out;
  };

  return {
    kind: "mock",
    label: "Mock backend",
    async createRun(objective, options = {}) {
      const fixture = pickFixture(objective);
      const id = `run_mock${(++counter).toString(36)}${Math.random().toString(36).slice(2, 6)}`;
      const auto = !!options.non_interactive;
      const script = fixture.events.filter((e) => !(auto && (e.pause || e.payload?.kind === "clarification_requested" || e.payload?.kind === "clarification_answered" || e.node === "clarify")));
      const run = { id, objective: String(objective), fixture, script, cursor: 0, events: [], listeners: new Set(), status: "running", phase: "understand", timer: null, answer: null };
      if (auto && fixture.needsClarification) {
        // Non-interactive: the pipeline assumes the default and records it as a caveat.
        const at = script.findIndex((e) => e.node === "understand" && e.type === "node_end");
        script.splice(at + 1, 0, { type: "tool_result", node: "understand", payload: { kind: "ambiguity_assumed", notes: ["\"revenue\" was not defined; item sales (price of delivered items) was assumed."] } });
      }
      runs.set(id, run);
      setTimeout(() => step(run), 250 * speed);
      return { run_id: id };
    },
    async getRun(id) { return view(find(id)); },
    async cancel(id) {
      const run = find(id);
      if (["succeeded", "failed", "partial", "cancelled"].includes(run.status)) return view(run);
      emit(run, { type: "cancel_requested", node: "pipeline", payload: {} });
      if (run.status === "paused") { finishCancel(run); return view(run); }
      run.status = "cancelling";
      return view(run);
    },
    async answer(id, answer) {
      const run = find(id);
      if (run.status !== "paused") throw new ApiError("This run is not waiting for an answer.", { code: "conflict", status: 409 });
      run.answer = String(answer);
      run.status = "running";
      step(run);
      return { ok: true };
    },
    async artifacts(id) {
      const run = find(id);
      return Object.values(run.fixture.artifacts).map(({ rows, ...meta }) => meta);
    },
    async artifact(id, aid) {
      const a = find(id).fixture.artifacts[aid];
      if (!a) throw new ApiError("Artifact not found.", { code: "not_found", status: 404 });
      return clone(a);
    },
    subscribe(id, { after = 0, onEvent, onState }) {
      const run = find(id);
      const l = { onEvent, onState };
      run.events.filter((e) => e.seq > after).forEach(onEvent);
      run.listeners.add(l);
      onState("live");
      return { close() { run.listeners.delete(l); } };
    },
  };
}
