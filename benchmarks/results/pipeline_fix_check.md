# Eval: pipeline_fix_check

**Execution accuracy: 29.4%** (5/17 runs correct; 17 tasks x 1 runs). Per-run accuracy: 29.4%.

## Setup

- Solver: `pipeline`
- Model: `gpt-6-luna`; versions reported by the API: `gpt-6-luna`
- LLM settings: {"custom_base_url": false, "max_attempts": 5, "temperature": "provider default", "timeout_s": 60.0}
- Connector: SparkJdbcConnector (Spark SQL over JDBC, role analyst_ro, schema olist)
- Dataset: olist, counts sha256 `cc40ada8d324361d`
- Task set sha256: `95fd20729d096329`
- Code revision: `d8fd41d-dirty`
- Date: 2026-12-15

## Usage

- LLM calls: 38, input tokens: 101742, output tokens: 16451
- Mean latency per run: 17.84s (LLM 17.84s, execution 0.0s)
- Error kinds across runs: {}
- Tasks always passed: 5, never passed: 12

## Statistics

- pass@1 (mean of per-task pass rates): 29.4%
- Wilson 95% CI of accuracy over runs: [13.3%, 53.1%]
- Per-run accuracy: mean 29.4%, stdev n/a
- Tasks passed by majority: 29.4% (95% CI [13.3%, 53.1%])
- Flaky tasks (pass some runs, not all): none
- Cost per correct answer: n/a (no pricing); tokens per correct answer: 23638.6
- Caveat: Intervals treat runs as independent and tasks as a random sample; both are only roughly true. With few tasks they are wide and approximate. See docs/eval.md.

## Pipeline

- Mean executed steps per run: 1.0; status counts: {"succeeded": 17}; answer source: artifact

## Clarification (ambiguous-metric tasks)

Clarified and correct are separate: asking a question is not a pass.

- Runs: 4 over 4 tasks; clarified 1 (25.0%), correct 0 (0.0%)
- Clarified and correct: 0; clarified but not correct: 1; correct without clarifying: 0
- Defaults assumed instead of asking: {"revenue = revenue_incl_freight (assumed default)": 1}

## Per-task pass rate

| task | difficulty | categories | flags | pass rate | errors |
|---|---|---|---|---|---|
| t04_monthly_orders_2017 | medium | time_window, aggregate |  | 1/1 |  |
| t12_total_revenue_2017 | hard | ambiguous_metric, aggregate, join | ambiguous_metric | 0/1 |  |
| t15_top_sellers_by_sales | easy | top_n, aggregate |  | 0/1 |  |
| t16_sp_buyers_out_of_state_sellers_top_categories | hard | multi_hop_join, join, top_n, aggregate |  | 1/1 |  |
| t21_monthly_item_revenue_mom_growth_2017 | hard | window_function, time_window, aggregate |  | 0/1 |  |
| t22_cumulative_delivered_orders_by_month | medium | window_function, time_window, aggregate |  | 0/1 |  |
| t24_three_month_moving_average_orders | hard | window_function, time_window, aggregate |  | 0/1 |  |
| t25_2017_cohort_next_month_retention | hard | cohort, window_function, multi_hop_join, data_quality_trap | trap | 0/1 |  |
| t26_second_order_within_90_days | hard | cohort, date_arithmetic, window_function |  | 1/1 |  |
| t29_p90_delivery_days_top_states | hard | percentile, date_arithmetic, window_function, geography |  | 0/1 |  |
| t30_states_with_most_sla_breaches | hard | date_arithmetic, ratio, geography, top_n, conditional_aggregate |  | 0/1 |  |
| t34_same_state_fulfilment_top_states | hard | geography, multi_hop_join, conditional_aggregate, top_n |  | 1/1 |  |
| t35_customers_with_geolocation_match | hard | geography, duplicate_join_trap, conditional_aggregate | trap | 1/1 |  |
| t37_average_order_value | hard | ambiguous_metric, aggregate, join | ambiguous_metric | 0/1 |  |
| t38_best_selling_product | hard | ambiguous_metric, top_n, aggregate | ambiguous_metric | 0/1 |  |
| t39_average_delivery_time | hard | ambiguous_metric, date_arithmetic, aggregate | ambiguous_metric | 0/1 |  |
| t43_delay_mentions_in_review_comments | medium | reviews, data_quality_trap, aggregate | trap | 0/1 |  |
