// Scripted runs for `?mock=1`. SAMPLE DATA: events have the real API shape (`event_type`, `node`,
// `payload`; see docs/api.md, docs/run-events.md and web/contract.json), the numbers
// are made up for the demo and are not Olist results.
// A `{ pause: true }` entry stops playback until the user answers; the mock then fills the
// "{{answer}}" placeholder of the clarification_resolved event.

import type { Loose } from "../lib/loose";

// One scripted step: an event to emit (the mock fills seq/ts) or a pause until the user answers.
export interface ScriptEvent {
  event_type: string;
  node: string | null;
  payload: Loose;
  duration_ms?: number;
  input_tokens?: number;
  output_tokens?: number;
  agent?: string;
  pause?: undefined;
}
export type ScriptStep = ScriptEvent | { pause: true };

export interface FixtureArtifact {
  artifact_id: string;
  tables: string[];
  columns: string[];
  rows: Loose[][];
  row_count: number;
  sql: string;
  elapsed_ms: number;
}

export interface Fixture {
  objective: string;
  status: string;
  events: ScriptStep[];
  artifacts: Record<string, FixtureArtifact>;
}

type Extra = Partial<Omit<ScriptEvent, "event_type" | "node" | "payload">>;

const T = (event_type: string, node: string | null, payload: Loose = {}, extra: Extra = {}): ScriptEvent => ({ event_type, node, payload, ...extra });
const ms = (n: number): Extra => ({ duration_ms: n });
const llm = (node: string, model: string, i: number, o: number, d: number): ScriptEvent => T("llm_call", node, { model }, { input_tokens: i, output_tokens: o, duration_ms: d });
const kind = (node: string, k: string, p: Loose = {}, extra: Extra = {}): ScriptEvent => T("tool_result", node, { kind: k, ...p }, extra);

const TABLES_USED: Record<string, string[]> = { s1: ["order_items", "orders"], s2: ["order_reviews", "orders"] };
const MODEL = "gpt-4.1-mini";
const TABLES: string[] = ["customers", "geolocation", "order_items", "order_payments", "order_reviews", "orders", "products", "sellers", "product_category_name_translation"];

function sqlStep(stepId: string, attempt: number, sql: string, result: Loose, dur: number): ScriptEvent[] {
  return [
    T("tool_call", "execute", { tool: "run_sql", step_id: stepId, attempt, sql }),
    T("tool_result", "execute", { tool: "run_sql", step_id: stepId, attempt, ...result }, ms(dur)),
  ];
}

const REVENUE_SQL = `SELECT SUM(oi.price) AS item_revenue
FROM order_items oi
JOIN orders o ON o.order_id = oi.order_id
WHERE o.order_status = 'delivered'
  AND o.order_purchase_timestamp >= DATE '2017-01-01'
  AND o.order_purchase_timestamp <  DATE '2018-01-01'`;

const REVENUE_REPORT = `# Total revenue in 2017

**Answer.** Using *item sales* (the price of delivered items, freight excluded), 2017 revenue in this sample run is **R$ 6,921,000**.

## Findings

| Metric | Definition | Value |
|---|---|---:|
| Revenue 2017 | sum of \`order_items.price\`, delivered orders | R$ 6,921,000 |

Item revenue of delivered orders in 2017 was R$ 6,921,000 ([the query result](artifact:art-7a1c0de5e1f2a9b30c41)).

## SQL used

\`\`\`sql
${REVENUE_SQL}
\`\`\`

## Caveats

- "Revenue" was clarified as item sales; payments received would include freight and differ.
- Only orders with status \`delivered\` are counted, by purchase date.
- Sample data from the built-in mock: do not quote this number.`;

const LATE_SQL_1 = `SELECT CASE WHEN o.delivered_at > o.order_estimated_delivery_date THEN 'late' ELSE 'on_time' END AS delivery,
       COUNT(*) AS orders, ROUND(AVG(r.review_score), 2) AS avg_score
FROM orders o JOIN order_reviews r ON r.order_id = o.order_id
GROUP BY 1`;

const LATE_SQL_2 = `SELECT CASE WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date THEN 'late' ELSE 'on_time' END AS delivery,
       COUNT(*) AS orders, ROUND(AVG(r.review_score), 2) AS avg_score
FROM orders o JOIN order_reviews r ON r.order_id = o.order_id
WHERE o.order_status = 'delivered' AND o.order_delivered_customer_date IS NOT NULL
GROUP BY 1
ORDER BY 1`;

const LATE_SQL_3 = `SELECT CASE
         WHEN d <= 0 THEN '0 on time or early'
         WHEN d <= 3 THEN '1-3 days late'
         WHEN d <= 7 THEN '4-7 days late'
         ELSE '8+ days late' END AS lateness,
       COUNT(*) AS orders, ROUND(AVG(review_score), 2) AS avg_score
FROM (
  SELECT r.review_score,
         DATE_PART('day', o.order_delivered_customer_date - o.order_estimated_delivery_date) AS d
  FROM orders o JOIN order_reviews r ON r.order_id = o.order_id
  WHERE o.order_status = 'delivered' AND o.order_delivered_customer_date IS NOT NULL
) t
GROUP BY 1
ORDER BY MIN(d)`;

const LATE_REPORT = `# Delivery delays and review scores

**Answer.** Yes. In this sample run, orders delivered after the estimated date have a much lower average review score, and the gap widens with the delay.

## Findings

| Delivery | Orders | Avg review score |
|---|---:|---:|
| On time | 88,000 | 4.29 |
| Late | 7,800 | 2.57 |

| Lateness | Orders | Avg review score |
|---|---:|---:|
| 0 on time or early | 88,000 | 4.29 |
| 1-3 days late | 3,100 | 3.21 |
| 4-7 days late | 2,300 | 2.28 |
| 8+ days late | 2,400 | 1.69 |

Late orders average a review score of 2.57 against 4.29 for on-time orders ([the on-time vs late result](artifact:art-b3f9120c44d7e8a56f10)). Orders 8 or more days late average 1.69 ([the lateness buckets](artifact:art-c8e4d2b7a9015f3e6d28)).

## Hypotheses

- **H1** Late delivery lowers review scores: supported (step s1, step s2).

## SQL used

\`\`\`sql
${LATE_SQL_2}
\`\`\`

\`\`\`sql
${LATE_SQL_3}
\`\`\`

## Caveats

- Association, not proof: late orders may differ in category or seller.
- The first query failed on an unknown column and was repaired (1 retry).
- Sample data from the built-in mock: do not quote these numbers.`;

const SQL_OF: Record<string, string> = {
  "art-7a1c0de5e1f2a9b30c41": REVENUE_SQL,
  "art-b3f9120c44d7e8a56f10": LATE_SQL_2,
  "art-c8e4d2b7a9015f3e6d28": LATE_SQL_3,
};

export const FIXTURES: Record<string, Fixture> = {
  revenue: {
    objective: "What was the total revenue in 2017?",
    status: "succeeded",
    events: [
      T("node_start", "understand"),
      kind("pipeline", "run_started", { objective: "What was the total revenue in 2017?" }),
      T("checkpoint", "clarify", {
        kind: "clarification_asked",
        questions: [{
          id: "q1", term: "revenue", text: "What should \"revenue\" mean here?",
          options: [
            { id: "a", label: "gross_merchandise_value: item price of orders that were not canceled, freight excluded", metric: "gross_merchandise_value" },
            { id: "b", label: "revenue_incl_freight: item price plus freight of non-canceled orders", metric: "revenue_incl_freight" },
            { id: "c", label: "payment_value: money actually paid by customers", metric: "payment_value" },
          ],
          default: "b", source: "semantic",
        }],
      }),
      T("node_end", "understand", {}, ms(310)),
      T("node_start", "clarify"),
      T("node_end", "clarify", {}, ms(2)),
      { pause: true },
      T("node_start", "understand"),
      T("checkpoint", "clarify", { kind: "clarification_resolved", clarified: { original_objective: "What was the total revenue in 2017?", objective: "What was the total revenue in 2017?\n\nClarifications:\n- {{answer}}", metric_definitions: [], metrics: [], answers: [{ question_id: "q1", term: "revenue", assumed: false, summary: "{{answer}}" }], assumptions: [] }, interactive: true }),
      T("node_end", "understand", {}, ms(120)),
      T("node_start", "explore"),
      kind("explore", "schema_explored", { tables: TABLES }),
      T("node_end", "explore", {}, ms(180)),
      T("node_start", "plan"),
      llm("plan", MODEL, 1420, 212, 1930),
      kind("plan", "plan_saved", { rev: 1, steps: 1 }),
      T("node_end", "plan", {}, ms(2010)),
      T("node_start", "execute"),
      llm("text2sql", MODEL, 2310, 96, 1170),
      ...sqlStep("s1", 1, REVENUE_SQL, {
        status: "ok", rows: 1, truncated: false, columns: ["item_revenue"],
        head: [[6921000.0]], artifact_id: "art-7a1c0de5e1f2a9b30c41",
      }, 412),
      T("node_end", "execute", {}, ms(1730)),
      T("node_start", "verify"),
      kind("verify", "verification", {
        finding_id: "f1", severity: "info", l1: [],
        critic: { verdict: "supported", reasons: ["The number matches the result cell."], valid: true, prompt_version: "v1" },
      }, ms(940)),
      llm("verify", MODEL, 880, 64, 910),
      kind("verify", "verified", { verdict: "pass", steps: { done: 1 }, empty_results: [], unreadable: [] }),
      T("node_end", "verify", {}, ms(980)),
      T("node_start", "report"),
      kind("pipeline", "final_report", { report_kind: "full", markdown: REVENUE_REPORT, markdown_truncated: false }),
      T("node_end", "report", {}, ms(60)),
      T("node_start", "reflect"),
      T("node_end", "reflect", {}, ms(20)),
    ],
    artifacts: {
      "art-7a1c0de5e1f2a9b30c41": { artifact_id: "art-7a1c0de5e1f2a9b30c41", tables: TABLES_USED.s1, columns: ["item_revenue"], rows: [[6921000.0]], row_count: 1, sql: SQL_OF["art-7a1c0de5e1f2a9b30c41"], elapsed_ms: 400 },
    },
  },

  late: {
    objective: "Do orders delivered later than estimated get lower review scores?",
    status: "succeeded",
    events: [
      T("node_start", "understand"),
      kind("pipeline", "run_started", { objective: "Do orders delivered later than estimated get lower review scores?" }),
      T("node_end", "understand", {}, ms(280)),
      T("node_start", "explore"),
      kind("explore", "schema_explored", { tables: TABLES }),
      T("node_end", "explore", {}, ms(150)),
      T("node_start", "plan"),
      llm("plan", MODEL, 1510, 340, 2480),
      kind("plan", "plan_saved", { rev: 1, steps: 2 }),
      T("node_end", "plan", {}, ms(2570)),
      T("node_start", "execute"),
      llm("text2sql", MODEL, 2450, 122, 1320),
      ...sqlStep("s1", 1, LATE_SQL_1, {
        status: "error", error_code: "unknown_reference", message: "column o.delivered_at does not exist (did you mean order_delivered_customer_date?)",
      }, 23),
      kind("repair", "repair_attempt", { index: 1, sql_hash: "3c4e3e197ee0", class: "unknown_reference", error_code: "unknown_reference", outcome: "failed" }),
      llm("repair", MODEL, 2780, 131, 1210),
      ...sqlStep("s1", 2, LATE_SQL_2, {
        status: "ok", rows: 2, truncated: false, columns: ["delivery", "orders", "avg_score"],
        head: [["late", 7800, 2.57], ["on_time", 88000, 4.29]], artifact_id: "art-b3f9120c44d7e8a56f10",
      }, 688),
      llm("text2sql", MODEL, 2480, 168, 1490),
      ...sqlStep("s2", 1, LATE_SQL_3, {
        status: "ok", rows: 4, truncated: false, columns: ["lateness", "orders", "avg_score"],
        head: [["0 on time or early", 88000, 4.29], ["1-3 days late", 3100, 3.21], ["4-7 days late", 2300, 2.28], ["8+ days late", 2400, 1.69]],
        artifact_id: "art-c8e4d2b7a9015f3e6d28",
      }, 905),
      T("node_end", "execute", {}, ms(7650)),
      T("node_start", "verify"),
      kind("verify", "verification", {
        finding_id: "f1", severity: "info", l1: [],
        critic: { verdict: "supported", reasons: ["Scores and counts match the stored results."], valid: true, prompt_version: "v1" },
      }, ms(1100)),
      kind("verify", "verification", {
        finding_id: "f2", severity: "warning",
        l1: [{ name: "fan_out", severity: "warning", message: "join to order_reviews can repeat orders with several reviews" }],
        critic: { verdict: "supported", reasons: ["Counts are review-level; stated in caveats."], valid: true, prompt_version: "v1" },
      }, ms(1250)),
      llm("verify", MODEL, 1260, 88, 1180),
      kind("verify", "verified", { verdict: "pass", steps: { done: 2 }, empty_results: [], unreadable: [] }),
      T("node_end", "verify", {}, ms(2400)),
      T("node_start", "report"),
      kind("pipeline", "final_report", { report_kind: "full", markdown: LATE_REPORT, markdown_truncated: false }),
      T("node_end", "report", {}, ms(70)),
      T("node_start", "reflect"),
      T("node_end", "reflect", {}, ms(25)),
    ],
    artifacts: {
      "art-b3f9120c44d7e8a56f10": { artifact_id: "art-b3f9120c44d7e8a56f10", tables: TABLES_USED.s1, columns: ["delivery", "orders", "avg_score"], rows: [["late", 7800, 2.57], ["on_time", 88000, 4.29]], row_count: 2, sql: SQL_OF["art-b3f9120c44d7e8a56f10"], elapsed_ms: 400 },
      "art-c8e4d2b7a9015f3e6d28": { artifact_id: "art-c8e4d2b7a9015f3e6d28", tables: TABLES_USED.s2, columns: ["lateness", "orders", "avg_score"], rows: [["0 on time or early", 88000, 4.29], ["1-3 days late", 3100, 3.21], ["4-7 days late", 2300, 2.28], ["8+ days late", 2400, 1.69]], row_count: 4, sql: SQL_OF["art-c8e4d2b7a9015f3e6d28"], elapsed_ms: 400 },
    },
  },
};


// ---------- fan-out run: 3 parallel investigators, one fails and is retried ----------

const ORCH = "ar_orch0001";
const AG = { s1: "ar_inv00s1a", s2: "ar_inv00s2a", s3: "ar_inv00s3a", s3r: "ar_inv00s3b" };
const A = (agent: string, ev: ScriptEvent): ScriptEvent => ({ ...ev, agent });
const fanKind = (agent: string, k: string, p: Loose = {}, extra: Extra = {}): ScriptEvent => A(agent, kind("execute", k, p, extra));
const inv = (id: string, step: string, extra: Loose = {}): ScriptEvent => fanKind(id, "investigator_started", { step_id: step, agent_run_id: id, invocation: 1000, budget: { max_tokens: 18000, max_steps: 8, max_sql_calls: 6 }, ...extra });
const done = (id: string, step: string, status: string, findings: number, tokens: number, error: string | null = null): ScriptEvent => fanKind(id, "investigator_finished", { step_id: step, agent_run_id: id, status, findings, tokens, error });
const agentLlm = (id: string, i: number, o: number, d: number): ScriptEvent => A(id, llm("execute", MODEL, i, o, d));
const agentSql = (id: string, step: string, attempt: number, sql: string, result: Loose, dur: number): ScriptEvent[] => sqlStep(step, attempt, sql, result, dur).map((e) => A(id, e));

const MONTHLY_SQL = `SELECT to_char(o.order_purchase_timestamp, 'YYYY-MM') AS month,
       COUNT(*) AS orders
FROM orders o
WHERE o.order_purchase_timestamp >= DATE '2017-01-01'
  AND o.order_purchase_timestamp <  DATE '2018-01-01'
GROUP BY 1
ORDER BY 1`;
const STATUS_SQL = `SELECT o.order_status, COUNT(*) AS orders
FROM orders o
WHERE o.order_purchase_timestamp >= DATE '2017-01-01'
  AND o.order_purchase_timestamp <  DATE '2018-01-01'
GROUP BY 1
ORDER BY 2 DESC`;
const CATEGORY_SQL = `SELECT t.product_category_name_english AS category,
       COUNT(*) FILTER (WHERE EXTRACT(year FROM o.order_purchase_timestamp) = 2016) AS orders_2016,
       COUNT(*) FILTER (WHERE EXTRACT(year FROM o.order_purchase_timestamp) = 2017) AS orders_2017
FROM order_items oi
JOIN orders o ON o.order_id = oi.order_id
JOIN products p ON p.product_id = oi.product_id
JOIN product_category_name_translation t ON t.product_category_name = p.product_category_name
GROUP BY 1
ORDER BY orders_2017 DESC
LIMIT 6`;

const MONTHLY_ROWS: Loose[][] = [["2017-01", 800], ["2017-02", 1780], ["2017-03", 2682], ["2017-04", 2404], ["2017-05", 3700], ["2017-06", 3245], ["2017-07", 4026], ["2017-08", 4331], ["2017-09", 4285], ["2017-10", 4631], ["2017-11", 7544], ["2017-12", 5673]];
const STATUS_ROWS: Loose[][] = [["delivered", 38400], ["shipped", 520], ["canceled", 330], ["unavailable", 290], ["invoiced", 210], ["processing", 205]];
const CATEGORY_ROWS: Loose[][] = [["bed_bath_table", 233, 3598], ["health_beauty", 156, 3128], ["sports_leisure", 132, 2680], ["furniture_decor", 93, 2744], ["computers_accessories", 74, 2470], ["housewares", 62, 2213]];
const A_MONTHLY = "art-5f0a1c7e2b9d4a63", A_STATUS = "art-8d21e6c04b7f1a95", A_CATEGORY = "art-3c9b7a1e5d204f68";

const FAN_REPORT = `# Monthly orders in 2017

**Answer.** Order volume grew almost every month of 2017 and peaked in November. This is sample data from the built-in mock: do not quote these numbers.

## Findings

Orders per month rose from 800 in January to 4,631 in October before the November peak of 7,544 (\`${A_MONTHLY}\`). November was almost ten times January's 800 orders (\`${A_MONTHLY}\`). December fell back to 5,673 orders (\`${A_MONTHLY}\`).

Delivered orders were 38,400 of the 39,955 orders placed in 2017 (\`${A_STATUS}\`). Cancelled orders were 330 (\`${A_STATUS}\`).

Among the largest categories, bed_bath_table grew from 233 orders in 2016 to 3,598 in 2017 (\`${A_CATEGORY}\`). The growth is broad: no single category explains the whole increase.

| Month | Orders |
|---|---:|
| 2017-01 | 800 |
| 2017-10 | 4,631 |
| 2017-11 | 7,544 |

## SQL used

\`\`\`sql
${MONTHLY_SQL}
\`\`\`

## Caveats

- Step s3 ran twice: its first investigator timed out and a second one finished the job.
- Association only: the data does not say why volume rose.

## Run

- plan revision 1
- tokens: 41200, orchestrator steps: 2
- claim coverage: 7/8 quantitative statements trace to a stored result (88%)`;

const SQL_FAN: Record<string, string> = { [A_MONTHLY]: MONTHLY_SQL, [A_STATUS]: STATUS_SQL, [A_CATEGORY]: CATEGORY_SQL };
const artifactOf = (id: string, tables: string[], columns: string[], rows: Loose[][], sql: string): FixtureArtifact => ({ artifact_id: id, tables, columns, rows, row_count: rows.length, sql, elapsed_ms: 380 });

FIXTURES.fanout = {
  objective: "How did monthly order volume develop in 2017, and which categories drove it?",
  status: "succeeded",
  events: [
    T("node_start", "understand"),
    kind("pipeline", "run_started", { objective: "How did monthly order volume develop in 2017, and which categories drove it?" }),
    T("node_end", "understand", {}, ms(260)),
    T("node_start", "explore"),
    kind("explore", "schema_explored", { tables: TABLES }),
    T("node_end", "explore", {}, ms(170)),
    T("node_start", "plan"),
    llm("plan", MODEL, 1610, 402, 2650),
    kind("plan", "plan_saved", { rev: 1, steps: 3 }),
    T("node_end", "plan", {}, ms(2720)),
    T("node_start", "execute"),
    fanKind(ORCH, "fan_out_started", { wave: 0, step_ids: ["s1", "s2", "s3"], agent_run_ids: [AG.s1, AG.s2, AG.s3], max_parallel: 3, sub_budget: { max_tokens: 18000, max_steps: 8 }, timeout_s: 90, deferred: 0 }),
    inv(AG.s1, "s1"), inv(AG.s2, "s2"), inv(AG.s3, "s3"),
    agentLlm(AG.s1, 2210, 118, 2300), agentLlm(AG.s2, 2150, 96, 1900), agentLlm(AG.s3, 2890, 210, 3100),
    ...agentSql(AG.s2, "s2", 1, STATUS_SQL, { status: "ok", rows: 6, truncated: false, columns: ["order_status", "orders"], head: STATUS_ROWS, artifact_id: A_STATUS }, 640),
    ...agentSql(AG.s1, "s1", 1, MONTHLY_SQL, { status: "ok", rows: 12, truncated: false, columns: ["month", "orders"], head: MONTHLY_ROWS, artifact_id: A_MONTHLY }, 1100),
    A(AG.s3, T("tool_call", "execute", { tool: "run_sql", step_id: "s3", attempt: 1, sql: CATEGORY_SQL })),
    agentLlm(AG.s2, 1320, 160, 1700),
    done(AG.s2, "s2", "succeeded", 1, 3920),
    agentLlm(AG.s1, 1730, 214, 2200),
    done(AG.s1, "s1", "succeeded", 2, 6270),
    A(AG.s3, T("tool_result", "execute", { tool: "run_sql", step_id: "s3", attempt: 1, status: "error", error_code: "timeout", message: "statement exceeded the 25 s limit" }, ms(25000))),
    done(AG.s3, "s3", "failed", 0, 3100, "TimeoutError: the query exceeded 25 s"),
    fanKind(ORCH, "fan_out_collected", { steps: { s1: "done", s2: "done", s3: "failed" }, done: ["s1", "s2"], failed: ["s3"], findings: ["f1", "f2", "f3"], tokens: 13290 }),
    T("node_end", "execute", {}, ms(9800)),
    T("node_start", "verify"),
    kind("verify", "verification", { finding_id: "f1", severity: "info", l1: [], critic: { verdict: "supported", reasons: ["Peak and January figures match the result."], valid: true, prompt_version: "v1" } }, ms(900)),
    kind("verify", "verified", { verdict: "retry_execute", steps: { done: 2, failed: 1 }, empty_results: [], unreadable: [] }),
    T("node_end", "verify", {}, ms(1500)),
    T("node_start", "execute"),
    fanKind(ORCH, "fan_out_started", { wave: 0, step_ids: ["s3"], agent_run_ids: [AG.s3r], max_parallel: 3, sub_budget: { max_tokens: 24000, max_steps: 8 }, timeout_s: 90, deferred: 0 }),
    inv(AG.s3r, "s3", { budget: { max_tokens: 24000, max_steps: 8, max_sql_calls: 6 } }),
    agentLlm(AG.s3r, 3010, 188, 2600),
    ...agentSql(AG.s3r, "s3", 1, CATEGORY_SQL, { status: "ok", rows: 6, truncated: false, columns: ["category", "orders_2016", "orders_2017"], head: CATEGORY_ROWS, artifact_id: A_CATEGORY }, 2300),
    agentLlm(AG.s3r, 1500, 240, 2100),
    done(AG.s3r, "s3", "succeeded", 1, 6940),
    fanKind(ORCH, "fan_out_collected", { steps: { s3: "done" }, done: ["s3"], failed: [], findings: ["f4"], tokens: 6940 }),
    T("node_end", "execute", {}, ms(8200)),
    T("node_start", "verify"),
    kind("verify", "verification", { finding_id: "f4", severity: "info", l1: [], critic: { verdict: "supported", reasons: ["Category counts match the stored result."], valid: true, prompt_version: "v1" } }, ms(980)),
    llm("verify", MODEL, 1320, 90, 1150),
    kind("verify", "verified", { verdict: "pass", steps: { done: 3 }, empty_results: [], unreadable: [] }),
    T("node_end", "verify", {}, ms(1400)),
    T("node_start", "report"),
    kind("pipeline", "final_report", { report_kind: "full", markdown: FAN_REPORT, markdown_truncated: false }),
    T("node_end", "report", {}, ms(80)),
    T("node_start", "reflect"),
    T("node_end", "reflect", {}, ms(25)),
  ],
  artifacts: {
    [A_MONTHLY]: artifactOf(A_MONTHLY, ["orders"], ["month", "orders"], MONTHLY_ROWS, SQL_FAN[A_MONTHLY]),
    [A_STATUS]: artifactOf(A_STATUS, ["orders"], ["order_status", "orders"], STATUS_ROWS, SQL_FAN[A_STATUS]),
    [A_CATEGORY]: artifactOf(A_CATEGORY, ["order_items", "orders", "products", "product_category_name_translation"], ["category", "orders_2016", "orders_2017"], CATEGORY_ROWS, SQL_FAN[A_CATEGORY]),
  },
};

export function pickFixture(objective: unknown): Fixture {
  const o = String(objective).toLowerCase();
  if (/month|volume|trend|fan-?out|parallel/.test(o)) return FIXTURES.fanout;
  if (/revenue|sales|gmv/.test(o)) return FIXTURES.revenue;
  return FIXTURES.late;
}
