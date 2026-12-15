// Scripted runs for `?mock=1`. SAMPLE DATA: the shapes follow docs/run-events.md and
// docs/pipeline.md, the numbers are made up for the demo and are not Olist results.
// A `{ pause: true }` entry stops playback until the user answers.

const T = (type, node, payload = {}, extra = {}) => ({ type, node, payload, ...extra });
const ms = (n) => ({ duration_ms: n });
const llm = (node, model, i, o, d) => T("llm_call", node, { model }, { input_tokens: i, output_tokens: o, duration_ms: d });
const kind = (node, k, p = {}, extra = {}) => T("tool_result", node, { kind: k, ...p }, extra);

const MODEL = "gpt-4.1-mini";
const TABLES = ["customers", "geolocation", "order_items", "order_payments", "order_reviews", "orders", "products", "sellers", "product_category_name_translation"];

function sqlStep(stepId, attempt, sql, result, dur) {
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

The figure comes from [the query result](artifact:art_rev_1).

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

See [the on-time vs late result](artifact:art_late_2) and [the lateness buckets](artifact:art_late_3).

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

export const FIXTURES = {
  revenue: {
    objective: "What was the total revenue in 2017?",
    needsClarification: true,
    status: "succeeded",
    events: [
      T("node_start", "understand"),
      kind("pipeline", "run_started", { objective: "What was the total revenue in 2017?" }),
      T("node_end", "understand", {}, ms(310)),
      T("node_start", "clarify"),
      kind("clarify", "clarification_requested", {
        questions: [{
          id: "q1", term: "revenue", text: "What should \"revenue\" mean here?",
          options: [
            { id: "a", label: "Item sales: price of delivered items, freight excluded" },
            { id: "b", label: "Payments received, freight included" },
            { id: "c", label: "Gross merchandise value: all items, any order status" },
          ],
          default: "a",
        }],
      }),
      { pause: true },
      kind("clarify", "clarification_answered", { answer: "{{answer}}" }),
      T("node_end", "clarify", {}, ms(4200)),
      T("node_start", "understand"),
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
        head: [[6921000.0]], artifact_id: "art_rev_1",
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
      art_rev_1: { artifact_id: "art_rev_1", step_id: "s1", name: "Item revenue 2017", columns: ["item_revenue"], rows: [[6921000.0]], row_count: 1 },
    },
  },

  late: {
    objective: "Do orders delivered later than estimated get lower review scores?",
    needsClarification: false,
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
      kind("repair", "repair_attempt", { attempt: 1, failure_class: "unknown_reference", status: "failed" }),
      llm("repair", MODEL, 2780, 131, 1210),
      ...sqlStep("s1", 2, LATE_SQL_2, {
        status: "ok", rows: 2, truncated: false, columns: ["delivery", "orders", "avg_score"],
        head: [["late", 7800, 2.57], ["on_time", 88000, 4.29]], artifact_id: "art_late_2",
      }, 688),
      llm("text2sql", MODEL, 2480, 168, 1490),
      ...sqlStep("s2", 1, LATE_SQL_3, {
        status: "ok", rows: 4, truncated: false, columns: ["lateness", "orders", "avg_score"],
        head: [["0 on time or early", 88000, 4.29], ["1-3 days late", 3100, 3.21], ["4-7 days late", 2300, 2.28], ["8+ days late", 2400, 1.69]],
        artifact_id: "art_late_3",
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
      art_late_2: { artifact_id: "art_late_2", step_id: "s1", name: "On time vs late", columns: ["delivery", "orders", "avg_score"], rows: [["late", 7800, 2.57], ["on_time", 88000, 4.29]], row_count: 2 },
      art_late_3: { artifact_id: "art_late_3", step_id: "s2", name: "Lateness buckets", columns: ["lateness", "orders", "avg_score"], rows: [["0 on time or early", 88000, 4.29], ["1-3 days late", 3100, 3.21], ["4-7 days late", 2300, 2.28], ["8+ days late", 2400, 1.69]], row_count: 4 },
    },
  },
};

export function pickFixture(objective) {
  const o = String(objective).toLowerCase();
  if (/revenue|sales|gmv/.test(o)) return FIXTURES.revenue;
  return FIXTURES.late;
}
