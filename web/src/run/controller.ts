// The state machine behind the run page, free of React so it can be tested with a fake client and
// fake timers: it loads the run, follows the event stream (SSE, with a polling fallback inside the
// client), folds events into rows and per-agent state, re-fetches the agent list and the run view
// at the right moments, and performs the user's actions (answer, cancel, resume).
import { AGENT_KINDS, buildAgentTree, type AgentTree } from "../lib/agents";
import { PAUSED, TERMINAL, applyEvent, composeAnswer, newState, type RunState } from "../lib/events";
import type { Loose } from "../lib/loose";
import type { Agent, ArtifactDetail, ArtifactSummary, Client, ConnState, RunEvent, RunView, Subscription } from "../api/types";

export interface LoadError {
  code: string;
  message: string;
}

export type ArtifactEntry = ArtifactDetail | { error: string };

export interface RunSnapshot {
  version: number;
  id: string;
  loading: boolean;
  loadError: LoadError | null;
  run: RunView | null;
  status: string;
  objective: string;
  st: RunState;
  conn: ConnState;
  agents: Agent[];
  tagged: RunEvent[];
  agentStates: Map<string, RunState>;
  tree: AgentTree;
  answering: boolean;
  answerError: string;
  cancelBusy: boolean;
  cancelError: string;
  resumeBusy: boolean;
  artifacts: ArtifactSummary[] | null;
  artifactsError: string;
  loaded: Record<string, ArtifactEntry>;
}

export interface ControllerOptions {
  objective?: string;
  auto?: boolean;
  // called whenever the run's status or objective is learned (the recent-runs list lives outside)
  onStatus?: (status: string, objective: string) => void;
  pollMs?: number;
}

const MAX_TAGGED = 5000;
const schedule = (fn: () => void): void => {
  if (typeof requestAnimationFrame === "function") requestAnimationFrame(() => fn());
  else setTimeout(fn, 16);
};

export class RunController {
  private readonly client: Client;
  private readonly id: string;
  private readonly opts: ControllerOptions;
  private listeners = new Set<() => void>();
  private snap: RunSnapshot;
  private sub: Subscription | null = null;
  private pollTimer: ReturnType<typeof setTimeout> | undefined;
  private agentsTimer: ReturnType<typeof setTimeout> | undefined;
  private alive = false;
  private gen = 0; // StrictMode starts, stops and starts again: a stale boot must not carry on
  private ended = false;
  private autoSent = false;
  private flushPending = false;
  private treeKey = "";
  private tree: AgentTree | null = null;
  private inflight = new Map<string, Promise<void>>();
  private artifactsLoading = false;

  constructor(client: Client, id: string, opts: ControllerOptions = {}) {
    this.client = client;
    this.id = id;
    this.opts = opts;
    this.snap = {
      version: 0, id, loading: true, loadError: null, run: null, status: "running", objective: opts.objective ?? "",
      st: newState(), conn: "reconnecting", agents: [], tagged: [], agentStates: new Map(),
      tree: buildAgentTree([], [], {}), answering: false, answerError: "", cancelBusy: false, cancelError: "", resumeBusy: false,
      artifacts: null, artifactsError: "", loaded: {},
    };
  }

  // ----- store API (useSyncExternalStore) -----

  subscribe = (fn: () => void): (() => void) => {
    this.listeners.add(fn);
    return () => { this.listeners.delete(fn); };
  };

  getSnapshot = (): RunSnapshot => this.snap;

  private publish(patch: Partial<RunSnapshot> = {}): void {
    if (!this.alive && !patch.loading) return;
    this.snap = { ...this.snap, ...patch, tree: this.agentTree(), version: this.snap.version + 1 };
    this.listeners.forEach((l) => l());
  }

  // rows arrive in bursts: fold them, repaint once per frame
  private publishSoon(): void {
    if (this.flushPending) return;
    this.flushPending = true;
    schedule(() => { this.flushPending = false; if (this.alive) this.publish(); });
  }

  private agentTree(): AgentTree {
    const s = this.snap;
    const active = !TERMINAL.includes(s.status);
    const key = `${s.agents.length}|${s.agents.map((a) => a.status).join(",")}|${s.tagged.length}|${s.tagged.at(-1)?.seq ?? 0}|${active}`;
    if (!this.tree || this.treeKey !== key) {
      this.treeKey = key;
      this.tree = buildAgentTree(s.agents, s.tagged, { nowMs: s.st.lastTs ? Date.parse(s.st.lastTs) : null, runActive: active });
    }
    return this.tree;
  }

  // ----- lifecycle -----

  start(): void {
    if (this.alive) return;
    this.alive = true;
    void this.boot(++this.gen);
  }

  stop(): void {
    this.alive = false;
    this.sub?.close();
    this.sub = null;
    clearTimeout(this.pollTimer);
    clearTimeout(this.agentsTimer);
  }

  async retryLoad(): Promise<void> {
    this.publish({ loading: true, loadError: null });
    await this.boot(++this.gen);
  }

  private async boot(gen: number): Promise<void> {
    let run: RunView;
    try {
      run = await this.client.getRun(this.id);
    } catch (ex) {
      if (!this.alive || gen !== this.gen) return;
      const e = ex as { code?: string; message?: string };
      this.publish({ loading: false, loadError: { code: e.code ?? "error", message: e.message ?? "Request failed" } });
      return;
    }
    if (!this.alive || gen !== this.gen) return;
    const objective = run.objective || this.snap.objective;
    this.opts.onStatus?.(run.status, objective);
    this.publish({ loading: false, loadError: null, run, status: run.status, objective });
    this.connect();
    void this.loadAgents();
    this.schedulePoll(400);
  }

  // (Re)open the event stream after the events already shown. The server ends it when the run
  // finishes or pauses for an answer, so this is called again once the answer is accepted.
  private connect(): void {
    this.sub?.close();
    this.ended = false;
    this.sub = this.client.subscribe(this.id, {
      after: this.snap.st.lastSeq,
      onEvent: (ev) => this.onEvent(ev),
      onState: (conn) => { if (this.alive) this.publish({ conn }); },
      onEnd: () => { this.ended = true; this.schedulePoll(100); },
    });
  }

  private schedulePoll(ms = 2500): void {
    clearTimeout(this.pollTimer);
    this.pollTimer = setTimeout(async () => {
      if (!this.alive) return;
      try { await this.refresh(); } catch { /* the banner reports connection loss */ }
      if (this.alive && !TERMINAL.includes(this.snap.status)) this.schedulePoll(this.opts.pollMs ?? 2500);
    }, ms);
  }

  async refresh(): Promise<void> {
    const run = await this.client.getRun(this.id);
    if (!this.alive) return;
    this.opts.onStatus?.(run.status, this.snap.objective);
    if (this.ended && !TERMINAL.includes(run.status) && !PAUSED.includes(run.status)) this.connect(); // answered elsewhere, or resumed
    this.publish({ run, status: run.status });
    this.maybeAutoAnswer();
  }

  // Agent rows from GET /runs/{id}/agents; events tagged with `agent_run_id` keep the tree live
  // between fetches (same SSE connection: no second stream).
  async loadAgents(): Promise<void> {
    try {
      const agents = await this.client.agents(this.id);
      if (this.alive) this.publish({ agents });
    } catch { /* older API: the tree is built from events only */ }
  }

  private onEvent(ev: RunEvent): void {
    if (!this.alive) return;
    const s = this.snap;
    const k = (ev.payload as Loose)?.kind;
    applyEvent(s.st, ev);
    if (ev.agent_run_id) {
      if (s.tagged.length < MAX_TAGGED) s.tagged = [...s.tagged, ev];
      let st = s.agentStates.get(ev.agent_run_id);
      if (!st) { st = newState(); s.agentStates.set(ev.agent_run_id, st); }
      applyEvent(st, ev);
      if (AGENT_KINDS.includes(k)) { clearTimeout(this.agentsTimer); this.agentsTimer = setTimeout(() => void this.loadAgents(), 350); }
    }
    this.publishSoon();
    if (ev.event_type === "cancelled" || ev.event_type === "error" || k === "final_report" || k === "clarification_asked" || k === "clarification_resolved" || k === "clarification_assumed" || (ev.event_type === "node_end" && ev.node === "reflect")) this.schedulePoll(250);
    this.maybeAutoAnswer();
  }

  // ----- actions -----

  private maybeAutoAnswer(): void {
    const s = this.snap;
    if (!this.opts.auto || this.autoSent || s.answering) return;
    const qs = this.questions();
    // The API refuses an answer until the run view itself says "paused" (the question event comes a
    // moment earlier), so wait for the status; the poll scheduled by the event gets us here.
    const paused = PAUSED.includes(s.status);
    if (!paused || !qs || !qs.every((q) => q.default)) return;
    this.autoSent = true;
    void this.answer(composeAnswer(qs, {}));
  }

  // Structured questions from the events, else the plain text of GET /runs/{id}.
  questions(): NonNullable<RunSnapshot["st"]["clarification"]>["questions"] | null {
    const s = this.snap;
    if (s.st.clarification?.questions?.length) return s.st.clarification.questions;
    if (s.run?.question && PAUSED.includes(s.status)) return [{ id: "q1", text: s.run.question, options: [], default: null }];
    return null;
  }

  async answer(answer: string): Promise<boolean> {
    this.publish({ answering: true, answerError: "" });
    try {
      await this.client.answer(this.id, answer);
      const s = this.snap;
      s.st.clarification = null;
      this.publish({ answering: false, status: "running", run: s.run ? { ...s.run, status: "running", question: null } : s.run });
      this.connect();
      this.schedulePoll(300);
      return true;
    } catch (ex) {
      const notYet = (ex as { code?: string }).code === "not_waiting_for_answer";
      if (notYet && this.opts.auto && !this.snap.answerError) this.autoSent = false; // raced the pause: try again on the next poll
      this.publish({ answering: false, answerError: notYet && this.opts.auto ? "" : (ex as Error).message });
      return false;
    }
  }

  async cancel(): Promise<void> {
    this.publish({ cancelBusy: true, cancelError: "" });
    try {
      await this.client.cancel(this.id);
      await this.refresh();
      this.publish({ cancelBusy: false });
    } catch (ex) {
      this.publish({ cancelBusy: false, cancelError: `Could not cancel: ${(ex as Error).message}` });
    }
  }

  // POST /runs/{id}/resume continues a failed or partial run from its checkpoint.
  async resume(): Promise<void> {
    this.publish({ resumeBusy: true, cancelError: "" });
    try {
      await this.client.resume(this.id);
      this.publish({ resumeBusy: false, status: "running" });
      this.connect();
      this.schedulePoll(300);
    } catch (ex) {
      this.publish({ resumeBusy: false, cancelError: `Could not resume: ${(ex as Error).message}` });
    }
  }

  retryNow(): void {
    void this.refresh().catch(() => {});
  }

  // ----- artifacts (report tab) -----

  async loadArtifacts(): Promise<void> {
    if (this.snap.artifacts != null || this.artifactsLoading) return;
    this.artifactsLoading = true;
    let list: ArtifactSummary[] = [];
    let error = "";
    try { list = await this.client.artifacts(this.id); } catch (ex) { error = (ex as Error).message; }
    this.artifactsLoading = false;
    if (!this.alive) return;
    this.publish({ artifacts: list, artifactsError: error });
    // Previews feed the charts; a few small requests, kept to the first eight artifacts.
    await Promise.all(list.slice(0, 8).map((a) => this.loadArtifact(a.artifact_id)));
  }

  loadArtifact(aid: string): Promise<void> {
    if (this.snap.loaded[aid]) return Promise.resolve();
    let p = this.inflight.get(aid);
    if (!p) {
      p = this.client.artifact(this.id, aid).then(
        (d) => { this.snap.loaded = { ...this.snap.loaded, [aid]: d }; },
        (ex: Error) => { this.snap.loaded = { ...this.snap.loaded, [aid]: { error: ex.message } }; },
      ).then(() => { if (this.alive) this.publish(); });
      this.inflight.set(aid, p);
    }
    return p;
  }
}
