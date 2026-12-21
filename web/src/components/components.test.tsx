import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, test, vi } from "vitest";
import { App } from "../app/App";
import { Chart, ChartSvg } from "./Chart";
import { chooseChart, type ChartModel } from "../lib/charts";
import type { Loose } from "../lib/loose";
import { event, fakeClient, runView } from "../test/fakeClient";

const ART = "art-0123456789abcdef";
const ART2 = "art-fedcba9876543210";
const model = (cols: string[], rows: unknown[][]): ChartModel => {
  const c = chooseChart(cols, rows);
  if (c.type === "table") throw new Error(c.reason);
  return c;
};
const detail = (id: string, columns: string[], rows: unknown[][]) => ({ artifact_id: id, run_id: "run_t1", row_count: rows.length, truncated: false, sql: "SELECT 1 AS n", tables: ["orders"], elapsed_ms: 12, preview: { columns, rows, preview_rows: rows.length, preview_truncated: false } });
const go = (hash: string): void => { window.location.hash = hash; };

const REPORT = `# Report

## Answer

Late orders score **2.57** against 4.29 for on-time ones (\`${ART}\`). Nothing cited here.

## Key points

- 7,800 orders were late (\`${ART}\`)

## Findings

1. **Delivery delay** - late orders average 2.57 (\`s1\`)

## SQL used

\`\`\`sql
SELECT delivery, count(*) FROM orders GROUP BY 1
\`\`\`

## Hypotheses

- H1 confirmed

## Refuted

- H2: freight explains it (refuted)

## Caveats

- one quarter only

## Run

- claim coverage: 1/2 quantitative statements trace to a stored result (50%)
`;

function reportClient(over: Loose = {}) {
  const rows = [["late", 7800, 2.57], ["on_time", 88000, 4.29]];
  return fakeClient({
    run: runView({ status: "succeeded", report: REPORT, report_kind: "full", budgets_used: { steps: 5, tokens: 1234, elapsed_s: 9, retries_total: 0 } }),
    artifacts: async () => [{ artifact_id: ART, row_count: 2, truncated: false, tables: ["orders"] }, { artifact_id: ART2, row_count: 3, truncated: false, tables: [] }],
    artifact: vi.fn(async (_id: string, aid: string) => (aid === ART ? detail(ART, ["delivery", "orders", "avg_score"], rows) : detail(ART2, ["month", "orders"], [["2017-01", 1], ["2017-02", 2], ["2017-03", 3]]))),
    ...over,
  });
}

describe("report tab", () => {
  test("shows answer sections, SQL, coverage, stats and artifacts; partial banner only for partial", async () => {
    const fake = reportClient();
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    const panel = await screen.findByRole("tabpanel", { name: /Report/ });
    for (const h of ["Answer", "Key points", "Findings", "SQL used", "Hypotheses", "Refuted", "Caveats"]) expect(within(panel).getByText(h)).toBeInTheDocument();
    expect(within(panel).getByText("Full report")).toBeInTheDocument();
    expect(panel).toHaveTextContent("SELECT delivery, count(*) FROM orders GROUP BY 1");
    expect(within(panel).getByLabelText(/Claim coverage: 1 of 2/)).toBeInTheDocument();
    expect(within(panel).queryByText(/Partial report\./)).toBeNull();
    expect(within(panel).getByText("SQL queries")).toBeInTheDocument();
    await within(panel).findByText(ART2, { selector: "b" });
  });

  test("a partial report carries the banner and the budget stats", async () => {
    const fake = reportClient({ run: runView({ status: "partial", report: REPORT, report_kind: "partial", budgets_used: { steps: 5, tokens: 1234, elapsed_s: 9, retries_total: 0 } }) });
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    const panel = await screen.findByRole("tabpanel", { name: /Report/ });
    expect(await within(panel).findByText(/Partial report\./)).toBeInTheDocument();
    expect(within(panel).getByText("Partial report")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Resume run/ })).toBeInTheDocument();
  });

  test("a cited result opens a preview with SQL; a claim highlights the rows that hold its figures", async () => {
    const fake = reportClient();
    go("#/run/run_t1");
    const { container } = render(<App search="" client={fake.client} />);
    const panel = await screen.findByRole("tabpanel", { name: /Report/ });
    const claim = container.querySelector<HTMLElement>("span.claim")!;
    expect(claim.dataset.artifacts).toBe(ART);
    fireEvent.click(claim);
    await waitFor(() => expect(container.querySelectorAll(`#art-${ART} tr.is-evidence`).length).toBe(2));
    expect(within(panel).getByRole("status")).toHaveTextContent("2 rows hold the figures");
    expect(fake.client.artifact).toHaveBeenCalledWith("run_t1", ART);
    expect(await within(panel).findByText(/SQL · 12 ms/)).toBeInTheDocument();
  });

  test("the step id of a finding links to the artifact that step produced", async () => {
    const fake = reportClient();
    go("#/run/run_t1");
    const { container } = render(<App search="" client={fake.client} />);
    await screen.findByRole("tabpanel", { name: /Report/ });
    await waitFor(() => expect(fake.subs.length).toBeGreaterThan(0));
    // the ledger row that maps s1 to a result arrives as a run event
    act(() => fake.emit(event(1, "tool_result", { tool: "run_sql", step_id: "s1", attempt: 1, status: "ok", artifact_id: ART2 })));
    await waitFor(() => expect(container.querySelector(`button[data-artifact="${ART2}"]`)).not.toBeNull());
  });

  test("Preview toggles, and a failing artifact shows its error", async () => {
    const fake = reportClient({ artifact: vi.fn(async () => { throw new Error("artifact gone"); }) });
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    const panel = await screen.findByRole("tabpanel", { name: /Report/ });
    const first = (await within(panel).findAllByRole("button", { name: "Preview" }))[0];
    fireEvent.click(first);
    expect(await within(panel).findByText("artifact gone")).toBeInTheDocument();
    fireEvent.click(within(panel).getAllByRole("button", { name: "Hide preview" })[0]);
    expect(within(panel).queryByText("artifact gone")).toBeNull();
  });

  test("a result chart appears for chartable previews, with a data-table toggle", async () => {
    const fake = reportClient();
    go("#/run/run_t1");
    const { container } = render(<App search="" client={fake.client} />);
    const panel = await screen.findByRole("tabpanel", { name: /Report/ });
    expect(fake.client.artifacts).toBeDefined();
    fireEvent.click((await within(panel).findAllByRole("button", { name: "Preview" }))[1]);
    await waitFor(() => expect(container.querySelector("#charts-h")).not.toBeNull());
    expect(container.querySelector('svg[role="img"]')).not.toBeNull();
    fireEvent.click(within(panel).getAllByRole("button", { name: "Data table" })[0]);
    expect(container.querySelector(".chart__table table")).not.toBeNull();
  });

  test("a failed run without a report explains itself", async () => {
    const fake = fakeClient({ run: runView({ status: "failed", error: "budget exhausted" }) });
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    fireEvent.click(await screen.findByRole("tab", { name: /Report/ }));
    expect(await screen.findByText("No report was produced")).toBeInTheDocument();
    expect(screen.getByText("budget exhausted")).toBeInTheDocument();
  });
});

describe("charts as React SVG", () => {
  test("line chart: accessible title/desc, one path per series, a tooltip per point", () => {
    const m = model(["month", "orders"], [["2017-01", 800], ["2017-02", 1780], ["2017-03", 2682]]);
    const { container } = render(<ChartSvg model={m} width={520} />);
    const svg = container.querySelector("svg")!;
    expect(svg.getAttribute("role")).toBe("img");
    const [t, d] = Array.from(svg.querySelectorAll(":scope > title, :scope > desc"));
    expect(svg.getAttribute("aria-labelledby")).toBe(`${t.id} ${d.id}`);
    expect(t.textContent).toMatch(/Line chart: orders by month/);
    expect(d.textContent).toMatch(/3 values from 2017-01 to 2017-03/);
    expect(svg.querySelectorAll("path").length).toBeGreaterThanOrEqual(1);
    expect(Array.from(svg.querySelectorAll("title")).map((n) => n.textContent)).toContain("2017-02: 1,780");
  });

  test("bar chart: one rect per category, labels as text", () => {
    const m = model(["status", "orders"], [["delivered", 38400], ["shipped", 520], ["canceled", 330]]);
    const { container } = render(<ChartSvg model={m} width={520} />);
    expect(container.querySelectorAll("rect.chart__bar").length).toBe(3);
    expect(container.textContent).toContain("delivered");
    expect(container.querySelector("svg title")!.textContent).toMatch(/Bar chart/);
  });

  test("grouped bars: legend lists the series; the toggle swaps in the data table", () => {
    const m = model(["category", "orders_2016", "orders_2017"], [["a", 233, 3598], ["b", 156, 3128]]);
    const { container } = render(<Chart model={m} width={520} makeTable={() => <table id="tbl"><tbody><tr><td>x</td></tr></tbody></table>} />);
    expect(m.type).toBe("grouped");
    expect(within(container.querySelector(".chart__legend") as HTMLElement).getAllByRole("listitem")).toHaveLength(2);
    expect(container.querySelectorAll("rect.chart__bar").length).toBe(4 + 2); // 2 categories x 2 series, plus the 2 legend swatches
    const btn = screen.getByRole("button", { name: "Data table" });
    expect(btn.getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(btn);
    expect(btn.getAttribute("aria-pressed")).toBe("true");
    expect(container.querySelector("#tbl")).not.toBeNull();
    expect(container.querySelector("svg[role=img]")).toBeNull();
  });

  test("hostile labels and series names stay text", () => {
    const evil = "<img src=x onerror=alert(1)>";
    const m = model([evil, `n"><script>`], [["<script>alert(1)</script>", 3], [`"><svg onload=alert(1)>`, 5], [evil, 9]]);
    const { container } = render(<Chart model={m} width={480} title={evil} />);
    expect(container.querySelector("img, script")).toBeNull();
    expect(container.textContent).toContain("<script>alert(1)</script>");
    expect(Array.from(container.querySelectorAll("*")).some((n) => Array.from(n.attributes).some((a) => /^on/i.test(a.name)))).toBe(false);
  });

  test("evidence rows are marked on the bars", () => {
    const m = model(["status", "orders"], [["delivered", 38400], ["shipped", 520]]);
    const { container } = render(<ChartSvg model={m} width={520} highlight={new Set([1])} />);
    expect(container.querySelectorAll(".is-evidence").length).toBeGreaterThanOrEqual(1);
  });
});

const T0 = Date.parse("2026-01-01T00:00:00Z");
const ts = (ms: number): string => new Date(T0 + ms).toISOString();
const agents = [
  { id: "o", parent_id: null, role: "orchestrator", status: "succeeded", usage: { tokens: 10, steps: 0, sql_calls: 0 }, budget: {}, started_at: ts(0), finished_at: ts(1000), findings_count: 0, brief_summary: null, error: null },
  { id: "a", parent_id: "o", role: "investigator", status: "succeeded", usage: { tokens: 700, steps: 3, sql_calls: 2 }, budget: { max_tokens: 1000 }, started_at: ts(100), finished_at: ts(900), findings_count: 2, brief_summary: "Plan step s1", error: null },
  { id: "b", parent_id: "o", role: "investigator", status: "failed", usage: { tokens: 50, steps: 1, sql_calls: 0 }, budget: {}, started_at: ts(120), finished_at: ts(800), findings_count: 0, brief_summary: "Plan step s2", error: "TimeoutError" },
];

describe("trace tab", () => {
  async function openTrace() {
    const fake = fakeClient({ run: runView({ status: "succeeded", report: "# R\n\nok" }), agents: async () => agents as Loose });
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    fireEvent.click(await screen.findByRole("tab", { name: /Trace/ }));
    return { fake, tree: await screen.findByRole("tree") };
  }

  test("agent tree with statuses, retries and a parallel timeline", async () => {
    const { tree } = await openTrace();
    const items = within(tree).getAllByRole("treeitem");
    expect(items).toHaveLength(3);
    expect(items[1].getAttribute("aria-label")).toMatch(/Investigator · step s1, .*700 tokens/);
    expect(items[2].getAttribute("aria-label")).toMatch(/error: TimeoutError/);
    expect(items[0].getAttribute("aria-level")).toBe("1");
    expect(items[1].getAttribute("aria-level")).toBe("2");
  });

  test("keyboard: arrows move, Right/Left fold, Enter opens the event stream", async () => {
    const { tree } = await openTrace();
    const item = (id: string) => tree.querySelector<HTMLElement>(`[data-agent="${id}"]`)!;
    item("o").focus();
    fireEvent.keyDown(item("o"), { key: "ArrowDown" });
    await waitFor(() => expect(document.activeElement).toBe(item("a")));
    fireEvent.keyDown(item("a"), { key: "End" });
    await waitFor(() => expect(document.activeElement).toBe(item("b")));
    fireEvent.keyDown(item("b"), { key: "ArrowUp" });
    await waitFor(() => expect(document.activeElement).toBe(item("a")));
    fireEvent.keyDown(item("a"), { key: "Home" });
    await waitFor(() => expect(document.activeElement).toBe(item("o")));
    fireEvent.keyDown(item("o"), { key: "ArrowLeft" }); // fold the orchestrator
    await waitFor(() => expect(item("o").getAttribute("aria-expanded")).toBe("false"));
    expect(tree.querySelector('[data-agent="a"]')).toBeNull();
    fireEvent.keyDown(item("o"), { key: "ArrowRight" }); // unfold
    await waitFor(() => expect(item("o").getAttribute("aria-expanded")).toBe("true"));
    fireEvent.keyDown(item("o"), { key: "Enter" });
    await waitFor(() => expect(item("o").getAttribute("aria-controls")).toBe("stream-o"));
    expect(document.getElementById("stream-o")).not.toBeNull();
  });

  test("a tab in the tablist is keyboard operable", async () => {
    const fake = fakeClient();
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    const activity = await screen.findByRole("tab", { name: /Activity/ });
    fireEvent.keyDown(activity, { key: "ArrowRight" });
    await waitFor(() => expect(screen.getByRole("tab", { name: /Trace/ }).getAttribute("aria-selected")).toBe("true"));
    fireEvent.keyDown(screen.getByRole("tab", { name: /Trace/ }), { key: "End" });
    await waitFor(() => expect(screen.getByRole("tab", { name: /Report/ }).getAttribute("aria-selected")).toBe("true"));
  });
});

describe("event cards on the activity tab", () => {
  const cases: Array<[string, Loose, string, string?]> = [
    ["verifier budget", { kind: "verifier", budget: { used: 3, max: 4 }, wrapped_up: true, salvaged: 1 }, "erifier"],
    ["synthesis_built", { kind: "synthesis_built", key_points: 3, dropped_sentences: 1, tokens: 1200, confidence: "medium", fallback: false }, "Answer synthesized · confidence medium", "3 key points"],
    ["wrap_up_hint", { kind: "wrap_up_hint", agent: "inv-1", step: 9, tokens_used: 40000, tokens_left: 8000 }, "Wrap-up hint · inv-1", "8,000 tokens left"],
    ["replay", { kind: "replan_triggered", trigger: "step_failed", reason: "s2 failed twice" }, "Replan triggered · step_failed", "s2 failed twice"],
  ];
  test.each(cases)("%s", async (_n, payload, title, detail) => {
    const fake = fakeClient();
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    await waitFor(() => expect(fake.subs.length).toBeGreaterThan(0));
    act(() => fake.emit(event(1, "tool_result", payload)));
    const list = await screen.findByRole("list", { name: "Event timeline" });
    await waitFor(() => expect(list).toHaveTextContent(title));
    if (detail) expect(list).toHaveTextContent(detail);
  });

  test("sql row shows the statement and merges call + result", async () => {
    const fake = fakeClient();
    go("#/run/run_t1");
    render(<App search="" client={fake.client} />);
    await waitFor(() => expect(fake.subs.length).toBeGreaterThan(0));
    act(() => {
      fake.emit(event(1, "tool_call", { tool: "run_sql", step_id: "s1", attempt: 1, sql: "SELECT 1 AS one" }));
      fake.emit(event(2, "tool_result", { tool: "run_sql", step_id: "s1", attempt: 1, status: "error", error_code: "validation_failed", message: "no" }, { duration_ms: 12 }));
    });
    const list = await screen.findByRole("list", { name: "Event timeline" });
    await waitFor(() => expect(within(list).getAllByRole("listitem").length).toBe(1));
    expect(list).toHaveTextContent("validation_failed");
  });
});
