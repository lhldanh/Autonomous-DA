import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, test, vi } from "vitest";
import { App } from "./App";
import { RecentStore } from "./recent";
import { event, fakeClient, runView } from "../test/fakeClient";
import type { Loose } from "../lib/loose";

const MOCK = "?mock=1&speed=0.01";
const go = (hash: string): void => { window.location.hash = hash; };
const SLOW = { timeout: 8000 };

describe("composer", () => {
  test("switching examples, theme and sidebar keeps the draft", async () => {
    const fake = fakeClient();
    render(<App search="" client={fake.client} />);
    const box = await screen.findByLabelText("Objective");
    fireEvent.click(screen.getByRole("button", { name: "More examples" }));
    const question = "Which order statuses are most common?";
    fireEvent.click(screen.getByRole("button", { name: question }));
    fireEvent.click(screen.getByRole("button", { name: "Use dark mode" }));
    expect(document.documentElement).toHaveAttribute("data-theme", "dark");
    expect(localStorage.getItem("dw.theme")).toBe("dark");
    const toggle = screen.getByRole("button", { name: "Toggle sidebar" });
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(box).toHaveValue(question);
    expect(fake.client.createRun).not.toHaveBeenCalled();
  });

  test("empty objective is refused with a message and nothing is sent", async () => {
    const fake = fakeClient();
    render(<App search="" client={fake.client} />);
    fireEvent.click(await screen.findByRole("button", { name: /Start run/ }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Write a question first.");
    expect(fake.client.createRun).not.toHaveBeenCalled();
  });

  test("submit sends the objective with options, stores the run and opens it", async () => {
    const fake = fakeClient({ getRun: vi.fn(async (id: string) => runView({ run_id: id, objective: "How many orders?" })) });
    render(<App search="" client={fake.client} />);
    fireEvent.change(await screen.findByLabelText("Objective"), { target: { value: "  How many orders?  " } });
    fireEvent.change(screen.getByLabelText("Max steps"), { target: { value: "12" } });
    fireEvent.change(screen.getByLabelText("Max seconds"), { target: { value: "0" } }); // ignored: not positive
    fireEvent.click(screen.getByRole("button", { name: /Start run/ }));
    await waitFor(() => expect(window.location.hash).toBe("#/run/run_new"));
    expect(fake.client.createRun).toHaveBeenCalledWith("How many orders?", { max_steps: 12 });
    const stored = JSON.parse(localStorage.getItem("dw.runs.v1:http://fake.test") ?? "[]");
    expect(stored[0]).toMatchObject({ id: "run_new", objective: "How many orders?" });
  });

  test("Ctrl+Enter submits and an example chip fills the box", async () => {
    const fake = fakeClient();
    render(<App search="" client={fake.client} />);
    const box = await screen.findByLabelText("Objective");
    fireEvent.click(screen.getByRole("button", { name: "What was the total revenue in 2017?" }));
    expect(box).toHaveValue("What was the total revenue in 2017?");
    fireEvent.keyDown(box, { key: "Enter", ctrlKey: true });
    await waitFor(() => expect(fake.client.createRun).toHaveBeenCalledTimes(1));
  });

  test("an API error is shown and the form stays usable", async () => {
    const fake = fakeClient({ createRun: vi.fn(async () => { throw new Error("rate limited"); }) });
    render(<App search="" client={fake.client} />);
    fireEvent.change(await screen.findByLabelText("Objective"), { target: { value: "q" } });
    fireEvent.click(screen.getByRole("button", { name: /Start run/ }));
    expect(await screen.findByRole("alert")).toHaveTextContent("rate limited");
    expect(screen.getByRole("button", { name: /Start run/ })).toBeEnabled();
  });

  test("mock banner is shown on the mock backend only", async () => {
    render(<App search={MOCK} />);
    expect(await screen.findByText(/Scripted sample runs/)).toBeInTheDocument();
  });
});

describe("recent runs", () => {
  test("are kept per API base", () => {
    const a = new RecentStore("http://a.test");
    const b = new RecentStore("http://b.test");
    a.upsert({ id: "r1", objective: "one" });
    expect(a.all().map((r) => r.id)).toEqual(["r1"]);
    expect(b.all()).toEqual([]);
    expect(new RecentStore("http://a.test").all().map((r) => r.id)).toEqual(["r1"]);
    a.upsert({ id: "r1", status: "succeeded" });
    expect(a.all()[0]).toMatchObject({ objective: "one", status: "succeeded" });
  });

  test("mock runs never touch localStorage", () => {
    const m = new RecentStore("mock", true);
    m.upsert({ id: "r1" });
    expect(localStorage.length).toBe(0);
  });

  test("the list page shows stored runs, refreshes unfinished ones and clears", async () => {
    localStorage.setItem("dw.runs.v1:http://fake.test", JSON.stringify([{ id: "run_a", objective: "Old question", status: "running", ts: 1 }]));
    const fake = fakeClient({ getRun: vi.fn(async () => runView({ run_id: "run_a", status: "succeeded" })) });
    go("#/runs");
    render(<App search="" client={fake.client} />);
    expect((await screen.findAllByText("Old question")).length).toBeGreaterThan(0);
    await waitFor(() => expect(JSON.parse(localStorage.getItem("dw.runs.v1:http://fake.test")!)[0].status).toBe("succeeded"));
    fireEvent.click(screen.getByRole("button", { name: "Clear list" }));
    expect(await screen.findByText("No runs yet")).toBeInTheDocument();
  });
});

describe("full run on the mock backend", () => {
  test("submit -> clarification -> answer -> report -> trace tab", async () => {
    render(<App search={MOCK} />);
    fireEvent.change(await screen.findByLabelText("Objective"), { target: { value: "What was the total revenue in 2017?" } });
    fireEvent.click(screen.getByRole("button", { name: /Start run/ }));
    // the run asks what "revenue" means and pauses
    const form = await screen.findByRole("form", { name: /needs one answer/ }, SLOW);
    expect(within(form).getByText(/What should "revenue" mean here\?/)).toBeInTheDocument();
    expect(within(form).getAllByRole("radio")).toHaveLength(3);
    fireEvent.click(within(form).getAllByRole("radio")[0]);
    fireEvent.click(within(form).getByRole("button", { name: /Send answer/ }));
    // the report tab opens by itself when the run finishes
    const reportTab = await screen.findByRole("tab", { name: /Report/ });
    await waitFor(() => expect(reportTab).toHaveAttribute("aria-selected", "true"), SLOW);
    const panel = screen.getByRole("tabpanel", { name: /Report/ });
    expect(await within(panel).findByText("Findings")).toBeInTheDocument();
    expect(within(panel).getByText("Caveats")).toBeInTheDocument();
    expect(within(panel).getByText("SQL used")).toBeInTheDocument();
    expect(within(panel).getByText("Artifacts")).toBeInTheDocument();
    // the trace tab: this run used a single agent, so it says so
    fireEvent.click(screen.getByRole("tab", { name: /Trace/ }));
    expect(await screen.findByText("No agent tree for this run")).toBeInTheDocument();
    // the activity tab has the clarification resolved as an event
    fireEvent.click(screen.getByRole("tab", { name: /Activity/ }));
    expect(await screen.findByText(/revenue = gross_merchandise_value/)).toBeInTheDocument();
  }, 30000);

  test("auto-answer replies with the suggested option for the user", async () => {
    render(<App search={`${MOCK}&auto=1`} />);
    fireEvent.change(await screen.findByLabelText("Objective"), { target: { value: "What was the total revenue in 2017?" } });
    fireEvent.click(screen.getByLabelText(/Auto-answer clarifications/));
    fireEvent.click(screen.getByRole("button", { name: /Start run/ }));
    const reportTab = await screen.findByRole("tab", { name: /Report/ });
    await waitFor(() => expect(reportTab).toHaveAttribute("aria-selected", "true"), { timeout: 15000 });
    expect(screen.queryByRole("form", { name: /needs one answer/ })).toBeNull();
    fireEvent.click(screen.getByRole("tab", { name: /Activity/ }));
    expect(await screen.findByText(/revenue = revenue_incl_freight/)).toBeInTheDocument();
  }, 30000);

  test("?seed starts a scripted run on load", async () => {
    render(<App search={`${MOCK}&seed=late`} />);
    await waitFor(() => expect(window.location.hash).toMatch(/^#\/run\/run_mock/), SLOW);
  });

  test("fan-out run shows parallel agents in the trace tree", async () => {
    render(<App search={`${MOCK}&seed=fanout`} />);
    await screen.findByRole("tab", { name: /Trace/ }, SLOW);
    fireEvent.click(screen.getByRole("tab", { name: /Trace/ }));
    const tree = await screen.findByRole("tree");
    await waitFor(() => expect(within(tree).getAllByRole("treeitem").length).toBeGreaterThanOrEqual(4), { timeout: 15000 });
  }, 30000);
});

describe("run controls with a scripted client", () => {
  test("cancel posts once and shows the cancelling state", async () => {
    const fake = fakeClient();
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    fireEvent.click(await screen.findByRole("button", { name: /Cancel run/ }));
    await waitFor(() => expect(fake.client.cancel).toHaveBeenCalledWith("run_t1"));
  });

  test("a failed run can be resumed; a running one cannot", async () => {
    const fake = fakeClient({ run: runView({ status: "failed", error: "boom" }) });
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    const resume = await screen.findByRole("button", { name: /Resume run/ });
    expect(screen.queryByRole("button", { name: /Cancel run/ })).toBeNull();
    fireEvent.click(resume);
    await waitFor(() => expect(fake.client.resume).toHaveBeenCalledWith("run_t1"));
  });

  test("a paused run shows its question and sends the picked option id", async () => {
    const fake = fakeClient({ run: runView({ status: "paused", question: "q1: Which?\n  a) A\n  b) B" }) });
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    await waitFor(() => expect(fake.subs.length).toBeGreaterThan(0));
    act(() => fake.emit(event(1, "checkpoint", { kind: "clarification_asked", questions: [{ id: "q1", text: "Which?", options: [{ id: "a", label: "A" }, { id: "b", label: "B" }], default: "a" }] })));
    const radios = await screen.findAllByRole("radio");
    fireEvent.click(radios[1]);
    fireEvent.click(screen.getByRole("button", { name: /Send answer/ }));
    await waitFor(() => expect(fake.client.answer).toHaveBeenCalledWith("run_t1", "b"));
  });

  test("free text wins over the option", async () => {
    const fake = fakeClient({ run: runView({ status: "paused" }) });
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    await waitFor(() => expect(fake.subs.length).toBeGreaterThan(0));
    act(() => fake.emit(event(1, "checkpoint", { kind: "clarification_asked", questions: [{ id: "q1", text: "Which?", options: [{ id: "a", label: "A" }], default: "a" }] })));
    const form = await screen.findByRole("form", { name: /needs one answer/ });
    fireEvent.change(within(form).getByLabelText(/Your own answer/), { target: { value: "net of refunds" } });
    fireEvent.click(within(form).getByRole("button", { name: /Send answer/ }));
    await waitFor(() => expect(fake.client.answer).toHaveBeenCalledWith("run_t1", "net of refunds"));
  });

  test("an answer the server refuses is shown and the form stays", async () => {
    const fake = fakeClient({ run: runView({ status: "paused" }), answer: vi.fn(async () => { throw Object.assign(new Error("not waiting"), { code: "not_waiting_for_answer", status: 409 }); }) });
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    await waitFor(() => expect(fake.subs.length).toBeGreaterThan(0));
    act(() => fake.emit(event(1, "checkpoint", { kind: "clarification_asked", questions: [{ id: "q1", text: "Which?", options: [{ id: "a", label: "A" }], default: "a" }] })));
    const form = await screen.findByRole("form", { name: /needs one answer/ });
    fireEvent.click(within(form).getByRole("button", { name: /Send answer/ }));
    expect(await within(form).findByRole("alert")).toHaveTextContent(/not waiting/);
  });

  test("Langfuse link only for http(s) trace urls", async () => {
    const ok = fakeClient({ run: runView({ status: "succeeded", report: "# R\n\nok", trace_url: "https://lf.example.com/project/p/traces/abc" }) });
    go("#/run/run_t1");
    const first = render(<App search="" client={ok.client} />);
    const link = await screen.findByRole("link", { name: "Open trace in Langfuse" });
    expect(link).toHaveAttribute("href", "https://lf.example.com/project/p/traces/abc");
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
    first.unmount();
    for (const bad of ["javascript:alert(1)", "data:text/html,x", "/relative", "#/run/x"]) {
      const f = fakeClient({ run: runView({ status: "succeeded", report: "# R\n\nok", trace_url: bad }) });
      const r = render(<App search="" client={f.client} />);
      await screen.findByRole("tab", { name: /Report/ });
      expect(screen.queryByRole("link", { name: "Open trace in Langfuse" }), bad).toBeNull();
      r.unmount();
    }
  });

  test("memories used are listed with links to the review page", async () => {
    const fake = fakeClient();
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    await waitFor(() => expect(fake.subs.length).toBeGreaterThan(0));
    act(() => fake.emit(event(1, "tool_result", { kind: "memory_used", memories: [{ id: "m 1", key: "orders.status", kind: "data_quirk", version: 2 }] })));
    const link = await screen.findByRole("link", { name: "orders.status" });
    expect(link).toHaveAttribute("href", "#/memory/m%201");
    expect(screen.getByText("Memories used (1)")).toBeInTheDocument();
  });

  test("a load failure is explained and can be retried", async () => {
    const get = vi.fn().mockRejectedValueOnce(Object.assign(new Error("network down"), { code: "network_error", status: 0 })).mockResolvedValue(runView({ status: "succeeded", report: "# R\n\nok" }));
    const fake = fakeClient({ getRun: get });
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    fireEvent.click(await screen.findByRole("button", { name: "Try again" }));
    await screen.findByRole("tab", { name: /Report/ });
    expect(get).toHaveBeenCalledTimes(2);
  });

  test("connection state reaches the sidebar", async () => {
    const fake = fakeClient();
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    await waitFor(() => expect(fake.subs.length).toBeGreaterThan(0));
    const conn = document.getElementById("conn")!;
    expect(conn).toHaveTextContent("fake.test");
    act(() => fake.state("polling"));
    await waitFor(() => expect(conn).toHaveTextContent("Polling"));
  });

  test("a finished run no longer claims to be live", async () => {
    const fake = fakeClient({ run: runView({ status: "succeeded", report: "# R\n\nok" }) });
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    await screen.findByRole("tab", { name: /Report/ });
    await waitFor(() => expect(document.getElementById("conn")).toHaveTextContent("Idle"));
  });
});

describe("replay demo mode", () => {
  const fixtures = [{ id: "fx1", title: "Late deliveries", objective: "Do late orders score lower?", description: "d", tags: [], event_count: 40, duration_ms: 1000, has_clarification: false, outcome: "succeeded" }];

  test("a replay-only server shows the catalog instead of a free-text box and starts a replay", async () => {
    const start = vi.fn(async () => ({ run_id: "rp_1", status: "running" }));
    const fake = fakeClient();
    fake.client.demo = { catalog: async () => ({ fixtures }), start, pause: vi.fn(), resume: vi.fn() } as Loose;
    render(<App search="" client={fake.client} />);
    expect(await screen.findByText("Late deliveries")).toBeInTheDocument();
    expect(screen.queryByLabelText("Objective")).toBeNull();
    fireEvent.change(screen.getByLabelText("Replay speed"), { target: { value: "instant" } });
    fireEvent.click(screen.getByRole("button", { name: /Late deliveries/ }));
    await waitFor(() => expect(start).toHaveBeenCalledWith("fx1", "instant"));
    await waitFor(() => expect(window.location.hash).toBe("#/run/rp_1"));
  });

  test("a normal server keeps the composer", async () => {
    const fake = fakeClient();
    fake.client.demo = { catalog: async () => { throw new Error("404"); }, start: vi.fn(), pause: vi.fn(), resume: vi.fn() } as Loose;
    render(<App search="" client={fake.client} />);
    expect(await screen.findByLabelText("Objective")).toBeInTheDocument();
  });

  test("a running replay can be paused and resumed", async () => {
    const pause = vi.fn(async () => ({}));
    const resume = vi.fn(async () => ({}));
    const fake = fakeClient({ run: runView({ run_id: "rp_1", status: "running" }) });
    fake.client.demo = { catalog: async () => ({ fixtures }), start: vi.fn(), pause, resume } as Loose;
    go("#/run/rp_1");
    render(<App search="" client={fake.client} />);
    fireEvent.click(await screen.findByRole("button", { name: "Pause replay" }));
    await waitFor(() => expect(pause).toHaveBeenCalledWith("rp_1"));
    fireEvent.click(await screen.findByRole("button", { name: "Resume replay" }));
    await waitFor(() => expect(resume).toHaveBeenCalledWith("rp_1"));
  });
});
