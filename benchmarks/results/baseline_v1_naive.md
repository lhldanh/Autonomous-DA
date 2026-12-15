# Eval: baseline_v1_naive

**Execution accuracy: 79.8%** (103/129 runs correct; 43 tasks x 3 runs). Per-run accuracy: 79.1%, 81.4%, 79.1%.

## Setup

- Solver: `naive`
- Model: `gpt-6-luna`; versions reported by the API: `gpt-6-luna`
- LLM settings: {"custom_base_url": false, "max_attempts": 5, "temperature": "provider default", "timeout_s": 60.0}
- Connector: SparkJdbcConnector (Spark SQL over JDBC, role analyst_ro, schema olist)
- Dataset: olist, counts sha256 `cc40ada8d324361d`
- Task set sha256: `b41524b390630b9a`
- Code revision: `e61e20c`
- Date: 2026-12-15

## Usage

- LLM calls: 129, input tokens: 62160, output tokens: 43605
- Mean latency per run: 4.698s (LLM 4.344s, execution 0.354s)
- Error kinds across runs: {}
- Tasks always passed: 32, never passed: 7

## Statistics

- pass@1 (mean of per-task pass rates): 79.8%
- Wilson 95% CI of accuracy over runs: [72.1%, 85.9%]
- Per-run accuracy: mean 79.8%, stdev 1.4%
- Tasks passed by majority: 81.4% (95% CI [67.4%, 90.3%])
- Flaky tasks (pass some runs, not all): `t29_p90_delivery_days_top_states`, `t30_states_with_most_sla_breaches`, `t31_delivery_time_buckets`, `t39_average_delivery_time`
- Cost per correct answer: n/a (no pricing); tokens per correct answer: 1026.8
- Caveat: Intervals treat runs as independent and tasks as a random sample; both are only roughly true. With few tasks they are wide and approximate. See docs/eval.md.

## Clarification (ambiguous-metric tasks)

Clarified and correct are separate: asking a question is not a pass.

- Runs: 15 over 5 tasks; clarified 0 (0.0%), correct 5 (33.3%)
- Clarified and correct: 0; clarified but not correct: 0; correct without clarifying: 5
- Defaults assumed instead of asking: {}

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
| t16_sp_buyers_out_of_state_sellers_top_categories | hard | multi_hop_join, join, top_n, aggregate |  | 3/3 |  |
| t17_items_without_category_or_translation | medium | data_quality_trap, join, conditional_aggregate | trap | 3/3 |  |
| t18_perfumery_name_description_lengths | medium | data_quality_trap, join, aggregate | trap | 3/3 |  |
| t19_orders_without_items_by_status | medium | data_quality_trap, join, aggregate | trap | 3/3 |  |
| t20_repeat_buyers | medium | data_quality_trap, aggregate, join | trap | 3/3 |  |
| t21_monthly_item_revenue_mom_growth_2017 | hard | window_function, time_window, aggregate |  | 0/3 |  |
| t22_cumulative_delivered_orders_by_month | medium | window_function, time_window, aggregate |  | 0/3 |  |
| t23_top_seller_per_state | hard | window_function, multi_hop_join, aggregate |  | 3/3 |  |
| t24_three_month_moving_average_orders | hard | window_function, time_window, aggregate |  | 0/3 |  |
| t25_2017_cohort_next_month_retention | hard | cohort, window_function, multi_hop_join, data_quality_trap | trap | 0/3 |  |
| t26_second_order_within_90_days | hard | cohort, date_arithmetic, window_function |  | 3/3 |  |
| t27_cancellation_rate_by_year | medium | conditional_aggregate, time_window, ratio |  | 3/3 |  |
| t28_median_delivery_days | hard | percentile, date_arithmetic, window_function |  | 3/3 |  |
| t29_p90_delivery_days_top_states | hard | percentile, date_arithmetic, window_function, geography | flaky | 2/3 |  |
| t30_states_with_most_sla_breaches | hard | date_arithmetic, ratio, geography, top_n, conditional_aggregate | flaky | 1/3 |  |
| t31_delivery_time_buckets | medium | date_arithmetic, conditional_aggregate, aggregate | flaky | 2/3 |  |
| t32_customers_in_both_2017_and_2018 | hard | set_logic, data_quality_trap, join | trap | 3/3 |  |
| t33_sellers_without_five_star_reviews | hard | set_logic, reviews, multi_hop_join, duplicate_join_trap | trap | 3/3 |  |
| t34_same_state_fulfilment_top_states | hard | geography, multi_hop_join, conditional_aggregate, top_n |  | 3/3 |  |
| t35_customers_with_geolocation_match | hard | geography, duplicate_join_trap, conditional_aggregate | trap | 3/3 |  |
| t36_orders_with_multiple_payment_types | medium | payments, duplicate_join_trap, aggregate | trap | 3/3 |  |
| t37_average_order_value | hard | ambiguous_metric, aggregate, join | ambiguous_metric | 0/3 |  |
| t38_best_selling_product | hard | ambiguous_metric, top_n, aggregate | ambiguous_metric | 0/3 |  |
| t39_average_delivery_time | hard | ambiguous_metric, date_arithmetic, aggregate | ambiguous_metric, flaky | 2/3 |  |
| t40_active_customers_2018 | hard | ambiguous_metric, data_quality_trap, aggregate | ambiguous_metric, trap | 3/3 |  |
| t41_credit_card_installment_profile | medium | payments, conditional_aggregate, ratio |  | 3/3 |  |
| t42_distinct_review_ids | medium | reviews, data_quality_trap, aggregate | trap | 3/3 |  |
| t43_delay_mentions_in_review_comments | medium | reviews, data_quality_trap, aggregate | trap | 3/3 |  |
