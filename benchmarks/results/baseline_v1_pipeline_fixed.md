# Eval: baseline_v1_pipeline_fixed

**Execution accuracy: 69.8%** (30/43 runs correct; 43 tasks x 1 runs). Per-run accuracy: 69.8%.

## Setup

- Solver: `pipeline`
- Model: `gpt-6-luna`; versions reported by the API: `gpt-6-luna`
- LLM settings: {"custom_base_url": false, "max_attempts": 5, "temperature": "provider default", "timeout_s": 60.0}
- Connector: SparkJdbcConnector (Spark SQL over JDBC, role analyst_ro, schema olist)
- Dataset: olist, counts sha256 `cc40ada8d324361d`
- Task set sha256: `b41524b390630b9a`
- Code revision: `d8fd41d-dirty`
- Date: 2026-12-15

## Usage

- LLM calls: 88, input tokens: 234176, output tokens: 31229
- Mean latency per run: 10.477s (LLM 10.477s, execution 0.0s)
- Error kinds across runs: {}
- Tasks always passed: 30, never passed: 13

## Statistics

- pass@1 (mean of per-task pass rates): 69.8%
- Wilson 95% CI of accuracy over runs: [54.9%, 81.4%]
- Per-run accuracy: mean 69.8%, stdev n/a
- Tasks passed by majority: 69.8% (95% CI [54.9%, 81.4%])
- Flaky tasks (pass some runs, not all): none
- Cost per correct answer: n/a (no pricing); tokens per correct answer: 8846.8
- Caveat: Intervals treat runs as independent and tasks as a random sample; both are only roughly true. With few tasks they are wide and approximate. See docs/eval.md.

## Pipeline

- Mean executed steps per run: 1.02; status counts: {"succeeded": 43}; answer source: artifact

## Clarification (ambiguous-metric tasks)

Clarified and correct are separate: asking a question is not a pass.

- Runs: 5 over 5 tasks; clarified 1 (20.0%), correct 1 (20.0%)
- Clarified and correct: 0; clarified but not correct: 1; correct without clarifying: 1
- Defaults assumed instead of asking: {"revenue = revenue_incl_freight (assumed default)": 1}

## Per-task pass rate

| task | difficulty | categories | flags | pass rate | errors |
|---|---|---|---|---|---|
| t01_delivered_order_count | easy | aggregate |  | 1/1 |  |
| t02_average_review_score | easy | aggregate, reviews |  | 1/1 |  |
| t03_top_states_by_customers | easy | top_n, geography |  | 1/1 |  |
| t04_monthly_orders_2017 | medium | time_window, aggregate |  | 1/1 |  |
| t05_quarterly_item_revenue_2017 | medium | time_window, join, aggregate |  | 1/1 |  |
| t06_late_delivery_rate | medium | ratio, aggregate |  | 1/1 |  |
| t07_top_categories_by_items | medium | top_n, join |  | 1/1 |  |
| t08_avg_credit_card_installments | easy | payments, aggregate |  | 1/1 |  |
| t09_orders_by_payment_type | medium | payments, aggregate |  | 1/1 |  |
| t10_review_score_late_deliveries | medium | reviews, join, ratio |  | 1/1 |  |
| t11_state_highest_avg_freight | medium | geography, join, top_n |  | 1/1 |  |
| t12_total_revenue_2017 | hard | ambiguous_metric, aggregate, join | ambiguous_metric | 0/1 |  |
| t13_voucher_orders_item_revenue | hard | join, payments, duplicate_join_trap | trap | 1/1 |  |
| t14_delivered_orders_with_one_star_review | hard | reviews, join, duplicate_join_trap | trap | 1/1 |  |
| t15_top_sellers_by_sales | easy | top_n, aggregate |  | 0/1 |  |
| t16_sp_buyers_out_of_state_sellers_top_categories | hard | multi_hop_join, join, top_n, aggregate |  | 1/1 |  |
| t17_items_without_category_or_translation | medium | data_quality_trap, join, conditional_aggregate | trap | 1/1 |  |
| t18_perfumery_name_description_lengths | medium | data_quality_trap, join, aggregate | trap | 1/1 |  |
| t19_orders_without_items_by_status | medium | data_quality_trap, join, aggregate | trap | 1/1 |  |
| t20_repeat_buyers | medium | data_quality_trap, aggregate, join | trap | 1/1 |  |
| t21_monthly_item_revenue_mom_growth_2017 | hard | window_function, time_window, aggregate |  | 0/1 |  |
| t22_cumulative_delivered_orders_by_month | medium | window_function, time_window, aggregate |  | 0/1 |  |
| t23_top_seller_per_state | hard | window_function, multi_hop_join, aggregate |  | 1/1 |  |
| t24_three_month_moving_average_orders | hard | window_function, time_window, aggregate |  | 0/1 |  |
| t25_2017_cohort_next_month_retention | hard | cohort, window_function, multi_hop_join, data_quality_trap | trap | 0/1 |  |
| t26_second_order_within_90_days | hard | cohort, date_arithmetic, window_function |  | 1/1 |  |
| t27_cancellation_rate_by_year | medium | conditional_aggregate, time_window, ratio |  | 1/1 |  |
| t28_median_delivery_days | hard | percentile, date_arithmetic, window_function |  | 1/1 |  |
| t29_p90_delivery_days_top_states | hard | percentile, date_arithmetic, window_function, geography |  | 1/1 |  |
| t30_states_with_most_sla_breaches | hard | date_arithmetic, ratio, geography, top_n, conditional_aggregate |  | 0/1 |  |
| t31_delivery_time_buckets | medium | date_arithmetic, conditional_aggregate, aggregate |  | 1/1 |  |
| t32_customers_in_both_2017_and_2018 | hard | set_logic, data_quality_trap, join | trap | 1/1 |  |
| t33_sellers_without_five_star_reviews | hard | set_logic, reviews, multi_hop_join, duplicate_join_trap | trap | 1/1 |  |
| t34_same_state_fulfilment_top_states | hard | geography, multi_hop_join, conditional_aggregate, top_n |  | 1/1 |  |
| t35_customers_with_geolocation_match | hard | geography, duplicate_join_trap, conditional_aggregate | trap | 0/1 |  |
| t36_orders_with_multiple_payment_types | medium | payments, duplicate_join_trap, aggregate | trap | 1/1 |  |
| t37_average_order_value | hard | ambiguous_metric, aggregate, join | ambiguous_metric | 0/1 |  |
| t38_best_selling_product | hard | ambiguous_metric, top_n, aggregate | ambiguous_metric | 0/1 |  |
| t39_average_delivery_time | hard | ambiguous_metric, date_arithmetic, aggregate | ambiguous_metric | 0/1 |  |
| t40_active_customers_2018 | hard | ambiguous_metric, data_quality_trap, aggregate | ambiguous_metric, trap | 1/1 |  |
| t41_credit_card_installment_profile | medium | payments, conditional_aggregate, ratio |  | 0/1 |  |
| t42_distinct_review_ids | medium | reviews, data_quality_trap, aggregate | trap | 1/1 |  |
| t43_delay_mentions_in_review_comments | medium | reviews, data_quality_trap, aggregate | trap | 0/1 |  |
