import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { createClient, POLL_MS } from "./client";
import type { Loose } from "../lib/loose";

type Call = { url: string; init: RequestInit };
let calls: Call[];
const reply = (status: number, body: unknown): Response => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
const stubFetch = (fn: (url: string, init: RequestInit) => Response | Promise<Response>): void => {
  vi.stubGlobal("fetch", vi.fn(async (url: string, init: RequestInit = {}) => { calls.push({ url, init }); return fn(url, init); }));
};
const header = (i: number, name: string): string | undefined => (calls[i].init.headers as Record<string, string>)[name];

beforeEach(() => { calls = []; });
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });

describe("http client", () => {
  test("createRun posts the objective with options and unwraps the body", async () => {
    stubFetch(() => reply(202, { run_id: "r1", status: "running" }));
    const api = createClient({ base: "http://api.test/" });
    expect(await api.createRun("q", { max_steps: 3 })).toMatchObject({ run_id: "r1" });
    expect(calls[0].url).toBe("http://api.test/runs");
    expect(calls[0].init.method).toBe("POST");
    expect(JSON.parse(calls[0].init.body as string)).toEqual({ objective: "q", options: { max_steps: 3 } });
    expect(api.label).toBe("http://api.test");
  });

  test("paths are encoded and actions hit their endpoints", async () => {
    stubFetch(() => reply(200, { run_id: "a/b", status: "running", agents: [], artifacts: [] }));
    const api = createClient({ base: "http://api.test" });
    await api.getRun("a/b"); await api.cancel("a/b"); await api.answer("a/b", "x"); await api.resume("a/b"); await api.agents("a/b"); await api.artifacts("a/b"); await api.artifact("a/b", "art 1");
    expect(calls.map((c) => `${c.init.method ?? "GET"} ${c.url.replace("http://api.test", "")}`)).toEqual([
      "GET /runs/a%2Fb", "POST /runs/a%2Fb/cancel", "POST /runs/a%2Fb/answer", "POST /runs/a%2Fb/resume", "GET /runs/a%2Fb/agents", "GET /runs/a%2Fb/artifacts", "GET /runs/a%2Fb/artifacts/art%201",
    ]);
    expect(JSON.parse(calls[2].init.body as string)).toEqual({ answer: "x" });
  });

  test("API errors keep their code and status; an unreachable API says so", async () => {
    stubFetch(() => reply(409, { error: { code: "not_waiting_for_answer", message: "run is not waiting for an answer" } }));
    const api = createClient({ base: "http://api.test" });
    await expect(api.answer("r", "a")).rejects.toMatchObject({ code: "not_waiting_for_answer", status: 409, message: "run is not waiting for an answer" });
    stubFetch(() => { throw new TypeError("failed to fetch"); });
    await expect(api.getRun("r")).rejects.toMatchObject({ code: "unreachable" });
    stubFetch(() => new Response("<html>", { status: 502 }));
    await expect(api.getRun("r")).rejects.toMatchObject({ code: "http_error", status: 502 });
  });

  test("X-Memory-Admin-Token: sent only once set, kept in sessionStorage, cleared by an empty value", async () => {
    stubFetch(() => reply(200, { items: [], total: 0, limit: 50, offset: 0 }));
    const api = createClient({ base: "http://api.test" });
    expect(api.memory!.hasToken()).toBe(false);
    await api.memory!.list("limit=50&offset=0");
    expect(header(0, "X-Memory-Admin-Token")).toBeUndefined();
    api.memory!.setToken("s3cret");
    expect(api.memory!.hasToken()).toBe(true);
    expect(sessionStorage.getItem("dw-memory-token")).toBe("s3cret");
    expect(localStorage.length).toBe(0);
    await api.memory!.list("status=stale");
    expect(calls[1].url).toBe("http://api.test/memory?status=stale");
    expect(header(1, "X-Memory-Admin-Token")).toBe("s3cret");
    await api.memory!.approve("m 1"); await api.memory!.reject("m1"); await api.memory!.edit("m1", "new text"); await api.memory!.remove("m1");
    expect(calls.slice(2).map((c) => [c.init.method, c.url.replace("http://api.test", ""), header(calls.indexOf(c), "X-Memory-Admin-Token")])).toEqual([
      ["POST", "/memory/m%201/approve", "s3cret"], ["POST", "/memory/m1/reject", "s3cret"], ["PATCH", "/memory/m1", "s3cret"], ["DELETE", "/memory/m1", "s3cret"],
    ]);
    expect(JSON.parse(calls[4].init.body as string)).toEqual({ content: "new text" });
    api.memory!.setToken("");
    expect(api.memory!.hasToken()).toBe(false);
    expect(sessionStorage.getItem("dw-memory-token")).toBeNull();
  });

  test("data source calls carry X-Datasources-Token separately", async () => {
    stubFetch(() => reply(200, { items: [] }));
    const api = createClient({ base: "http://api.test" });
    api.datasources!.setToken("dtok");
    await api.datasources!.list();
    expect(header(0, "X-Datasources-Token")).toBe("dtok");
    expect(header(0, "X-Memory-Admin-Token")).toBeUndefined();
  });

  test("replay demo calls", async () => {
    stubFetch(() => reply(200, { fixtures: [], run_id: "rp_1", status: "running" }));
    const api = createClient({ base: "http://api.test" });
    await api.demo!.catalog(); await api.demo!.start("fx", "4x"); await api.demo!.pause("rp_1"); await api.demo!.resume("rp_1");
    expect(calls.map((c) => `${c.init.method ?? "GET"} ${c.url.replace("http://api.test", "")}`)).toEqual(["GET /demo/runs", "POST /demo/runs", "POST /demo/runs/rp_1/pause", "POST /demo/runs/rp_1/resume"]);
    expect(JSON.parse(calls[1].init.body as string)).toEqual({ fixture_id: "fx", speed: "4x" });
  });
});

class FakeEventSource {
  static last: FakeEventSource;
  readyState = 0;
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  closed = false;
  listeners = new Map<string, (m: MessageEvent<string>) => void>();
  constructor(public url: string) { FakeEventSource.last = this; }
  addEventListener(name: string, fn: (m: MessageEvent<string>) => void): void { this.listeners.set(name, fn); }
  close(): void { this.closed = true; this.readyState = 2; }
  send(name: string, data: unknown): void { this.listeners.get(name)?.({ data: JSON.stringify(data) } as MessageEvent<string>); }
}
const ev = (seq: number): Loose => ({ seq, ts: "t", event_type: "node_start", node: "x", payload: {}, phase: null, agent_run_id: null, duration_ms: null });

describe("event stream", () => {
  test("SSE: events once per seq, state, and the end frame closes the stream", () => {
    vi.stubGlobal("EventSource", FakeEventSource);
    const api = createClient({ base: "http://api.test" });
    const seen: number[] = []; const states: string[] = []; const ends: Loose[] = [];
    api.subscribe("r1", { after: 1, onEvent: (e) => seen.push(e.seq), onState: (s) => states.push(s), onEnd: (e) => ends.push(e) });
    const es = FakeEventSource.last;
    expect(es.url).toBe("http://api.test/runs/r1/events"); // no ?after=: that would make the API answer JSON
    es.onopen?.();
    es.send("run_event", ev(1)); es.send("run_event", ev(2)); es.send("run_event", ev(2)); es.send("run_event", ev(3));
    es.listeners.get("run_event")?.({ data: "not json" } as MessageEvent<string>);
    es.send("end", { status: "succeeded", reason: "done", last_seq: 3 });
    expect(seen).toEqual([2, 3]);
    expect(states).toEqual(["live"]);
    expect(ends).toEqual([{ status: "succeeded", reason: "done", last_seq: 3 }]);
    expect(es.closed).toBe(true);
  });

  test("SSE: a dropped connection that the browser retries is 'reconnecting'", () => {
    vi.stubGlobal("EventSource", FakeEventSource);
    const states: string[] = [];
    createClient({ base: "http://api.test" }).subscribe("r1", { onEvent() {}, onState: (s) => states.push(s) });
    FakeEventSource.last.readyState = 0;
    FakeEventSource.last.onerror?.();
    expect(states).toEqual(["reconnecting"]);
  });

  test("SSE gives up -> falls back to polling ?after=, then stops when done", async () => {
    vi.useFakeTimers();
    vi.stubGlobal("EventSource", FakeEventSource);
    let n = 0;
    stubFetch(() => { n += 1; return reply(200, n === 1 ? { run_id: "r1", status: "running", events: [ev(1), ev(2)], next_after: 2, done: false } : { run_id: "r1", status: "succeeded", events: [ev(2), ev(3)], next_after: 3, done: true }); });
    const seen: number[] = []; const states: string[] = []; const ends: Loose[] = [];
    createClient({ base: "http://api.test" }).subscribe("r1", { onEvent: (e) => seen.push(e.seq), onState: (s) => states.push(s), onEnd: (e) => ends.push(e) });
    const es = FakeEventSource.last;
    es.readyState = 2;
    es.onerror?.();
    await vi.advanceTimersByTimeAsync(0);
    expect(calls[0].url).toBe("http://api.test/runs/r1/events?after=0");
    expect(states).toContain("polling");
    expect(seen).toEqual([1, 2]);
    await vi.advanceTimersByTimeAsync(POLL_MS);
    expect(calls[1].url).toBe("http://api.test/runs/r1/events?after=2");
    expect(seen).toEqual([1, 2, 3]);
    expect(ends).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(POLL_MS * 3);
    expect(calls).toHaveLength(2); // no more polling after the end
  });

  test("without EventSource it polls from the start; a failing poll reports disconnected and retries", async () => {
    vi.useFakeTimers();
    vi.stubGlobal("EventSource", undefined);
    let n = 0;
    stubFetch(() => { n += 1; if (n === 1) throw new TypeError("offline"); return reply(200, { run_id: "r1", status: "running", events: [ev(1)], next_after: 1, done: false }); });
    const states: string[] = []; const seen: number[] = [];
    const sub = createClient({ base: "http://api.test" }).subscribe("r1", { onEvent: (e) => seen.push(e.seq), onState: (s) => states.push(s) });
    await vi.advanceTimersByTimeAsync(0);
    expect(states).toEqual(["disconnected"]);
    await vi.advanceTimersByTimeAsync(POLL_MS);
    expect(states).toEqual(["disconnected", "polling"]);
    expect(seen).toEqual([1]);
    sub.close();
    await vi.advanceTimersByTimeAsync(POLL_MS * 3);
    expect(calls).toHaveLength(2);
  });

  test("close() stops the stream", () => {
    vi.stubGlobal("EventSource", FakeEventSource);
    const seen: number[] = [];
    const sub = createClient({ base: "http://api.test" }).subscribe("r1", { onEvent: (e) => seen.push(e.seq), onState() {} });
    sub.close();
    expect(FakeEventSource.last.closed).toBe(true);
  });
});
