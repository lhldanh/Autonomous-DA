# Eval: baseline_v0

**Execution accuracy: 93.3%** (42/45 runs correct; 15 tasks x 3 runs). Per-run accuracy: 93.3%, 93.3%, 93.3%.

## Setup

- Solver: `naive`
- Model: `gpt-6-luna`; versions reported by the API: `gpt-6-luna`
- LLM settings: {"custom_base_url": false, "max_attempts": 5, "temperature": "provider default", "timeout_s": 60.0}
- Connector: SparkJdbcConnector (Spark SQL over JDBC, role analyst_ro, schema olist)
- Dataset: olist, counts sha256 `cc40ada8d324361d`
- Task set sha256: `45f4675764ad310b`
- Code revision: `379cfa3`
- Date: 2026-12-15

## Usage

- LLM calls: 45, input tokens: 21291, output tokens: 6460
- Mean latency per run: 7.166s (LLM 6.889s, execution 0.276s)
- Error kinds across runs: {}
- Tasks always passed: 14, never passed: 1

## Per-task pass rate

| task | difficulty | categories | flags | pass rate | errors |
|---|---|---|---|---|---|
| t01_delivered_order_count | easy | aggregate |  | 3/3 |  |
| t02_average_review_score | easy | aggregate, reviews |  | 3/3 |  |
| t03_top_states_by_customers | easy | top_n, geography |  | 3/3 |  |
| t04_monthly_orders_2017 | medium | time_window, aggregate |  | 3/3 |  |
| t05_quarterly_item_revenue_2017 | medium | time_window, join, aggregate |  | 3/3 |  |
| t06_late_delivery_rate | medium | ratio, aggregate |  | 3/3 |  |
| t07_top_categories_by_items | medium | top_n, join |  | 3/3 |  |
| t08_avg_credit_card_installments | easy | payments, aggregate |  | 3/3 |  |
| t09_orders_by_payment_type | medium | payments, aggregate |  | 3/3 |  |
| t10_review_score_late_deliveries | medium | reviews, join, ratio |  | 3/3 |  |
| t11_state_highest_avg_freight | medium | geography, join, top_n |  | 3/3 |  |
| t12_total_revenue_2017 | hard | ambiguous_metric, aggregate, join | ambiguous_metric | 0/3 |  |
| t13_voucher_orders_item_revenue | hard | join, payments, duplicate_join_trap | trap | 3/3 |  |
| t14_delivered_orders_with_one_star_review | hard | reviews, join, duplicate_join_trap | trap | 3/3 |  |
| t15_top_sellers_by_sales | easy | top_n, aggregate |  | 3/3 |  |
