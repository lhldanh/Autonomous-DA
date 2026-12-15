# Gold suite v1 (ADA-233)

The v0 suite (t01..t15) was too easy to tell approaches apart: the naive solver scored 93.3% and only t12 (ambiguous revenue) failed. v1 adds 28 harder and more varied tasks (t16..t43), 43 in total, in `benchmarks/olist/tasks/`. t01..t15 are unchanged.

Every task has reference SQL valid in PostgreSQL and Spark SQL (unqualified table names, no `::`, no `percentile_*`, no `EPOCH`), an expected answer produced by running that SQL on the real database as the read-only role (`python -m dataworker.eval.gold fill`), and an independent polars re-derivation from the raw CSVs in `tests/eval/crosschecks.py` (one per task, plus one per alternative interpretation).

## Coverage

Tasks: 43 (5 easy, 18 medium, 20 hard); 5 ambiguous-metric tasks, 14 trap tasks, 26 tasks with multi-column/multi-row table answers. A task counts once per category it carries.

| category | easy | medium | hard | total |
|---|---|---|---|---|
| `aggregate` | 4 | 12 | 9 | 25 |
| `ambiguous_metric` | 0 | 0 | 5 | 5 |
| `cohort` | 0 | 0 | 2 | 2 |
| `conditional_aggregate` | 0 | 4 | 3 | 7 |
| `data_quality_trap` | 0 | 6 | 3 | 9 |
| `date_arithmetic` | 0 | 1 | 5 | 6 |
| `duplicate_join_trap` | 0 | 1 | 4 | 5 |
| `geography` | 1 | 1 | 4 | 6 |
| `join` | 0 | 8 | 6 | 14 |
| `multi_hop_join` | 0 | 0 | 5 | 5 |
| `payments` | 1 | 3 | 1 | 5 |
| `percentile` | 0 | 0 | 2 | 2 |
| `ratio` | 0 | 4 | 1 | 5 |
| `reviews` | 1 | 3 | 2 | 6 |
| `set_logic` | 0 | 0 | 2 | 2 |
| `time_window` | 0 | 4 | 2 | 6 |
| `top_n` | 2 | 2 | 4 | 8 |
| `window_function` | 0 | 1 | 7 | 8 |

New categories in v1: `multi_hop_join` (3+ table chains up to customers -> orders -> items -> sellers/products -> translation), `window_function` (running total, LAG growth, rank within group, moving average, row_number), `cohort` (first-purchase-month cohorts, repeat within 90 days), `conditional_aggregate`, `percentile`, `date_arithmetic`, `set_logic` and `data_quality_trap` (typo columns, NULL categories, orders without items, `customer_id` vs `customer_unique_id`, duplicate `review_id`, free-text typos). The `trap` flag is now tied to either `duplicate_join_trap` or `data_quality_trap`.

## Portable SQL notes

- Medians and percentiles use `ROW_NUMBER()`/`COUNT() OVER` with integer arithmetic (`rn * 2 IN (cnt, cnt + 1, cnt + 2)`, `rn * 10 >= 9 * cnt`) because `/` is integer division in PostgreSQL and floating point in Spark.
- Date differences use `EXTRACT(DAY|HOUR|MINUTE|SECOND FROM (ts1 - ts2))`; `EXTRACT(EPOCH ...)` is not available on intervals in Spark. Date offsets use `ts + INTERVAL '90' DAY`.
- Month keys are `YEAR * 100 + MONTH` (numeric in PostgreSQL, int in Spark; compared as numbers).
- Row-valued answers are capped at 100 rows (the Spark test cap); all tables here are far smaller.
- Ordered answers carry `order_sensitive: true` and a total `ORDER BY` (with a key tie-breaker); rounded answers use `abs_tol` 0.01 (0.1 for the 1-decimal moving average).

## Ambiguous and underspecified tasks

t12 (revenue), t37 (average order value), t38 (best-selling product), t39 (average delivery time) and t40 (active customers) use `ambiguous_metric` with `alternatives` and an `expected_clarification`. Execution accuracy accepts a result matching any interpretation and reports which one. Underspecified questions are modelled the same way (the expected behaviour is to ask or state the assumption); `GoldTask` has no "unanswerable / must refuse" kind, so questions the data cannot answer at all (profit, customer age) are not in the suite yet. That needs a new task kind and a runner/judge change, left as follow-up.

## Expected failures of the naive baseline

Estimated from the task design only; no LLM was run. The naive solver sees the schema descriptions and writes one SQL statement. "likely fail" means a first attempt typically hits a trap, a dialect problem or a multi-step construct; "at risk" means plausible but not certain; "likely pass" means a direct query works.

| task | difficulty | trap / feature | naive baseline |
|---|---|---|---|
| `t16_sp_buyers_out_of_state_sellers_top_categories` | hard | multi_hop_join, join, top_n, aggregate | at risk |
| `t17_items_without_category_or_translation` | medium | data_quality_trap, join, conditional_aggregate | likely fail |
| `t18_perfumery_name_description_lengths` | medium | data_quality_trap, join, aggregate | at risk |
| `t19_orders_without_items_by_status` | medium | data_quality_trap, join, aggregate | likely fail |
| `t20_repeat_buyers` | medium | data_quality_trap, aggregate, join | likely pass |
| `t21_monthly_item_revenue_mom_growth_2017` | hard | window_function, time_window, aggregate | likely fail |
| `t22_cumulative_delivered_orders_by_month` | medium | window_function, time_window, aggregate | at risk |
| `t23_top_seller_per_state` | hard | window_function, multi_hop_join, aggregate | likely fail |
| `t24_three_month_moving_average_orders` | hard | window_function, time_window, aggregate | likely fail |
| `t25_2017_cohort_next_month_retention` | hard | cohort, window_function, multi_hop_join, data_quality_trap | likely fail |
| `t26_second_order_within_90_days` | hard | cohort, date_arithmetic, window_function | likely fail |
| `t27_cancellation_rate_by_year` | medium | conditional_aggregate, time_window, ratio | likely pass |
| `t28_median_delivery_days` | hard | percentile, date_arithmetic, window_function | likely fail |
| `t29_p90_delivery_days_top_states` | hard | percentile, date_arithmetic, window_function, geography | likely fail |
| `t30_states_with_most_sla_breaches` | hard | date_arithmetic, ratio, geography, top_n, conditional_aggregate | likely fail |
| `t31_delivery_time_buckets` | medium | date_arithmetic, conditional_aggregate, aggregate | at risk |
| `t32_customers_in_both_2017_and_2018` | hard | set_logic, data_quality_trap, join | at risk |
| `t33_sellers_without_five_star_reviews` | hard | set_logic, reviews, multi_hop_join, duplicate_join_trap | likely fail |
| `t34_same_state_fulfilment_top_states` | hard | geography, multi_hop_join, conditional_aggregate, top_n | likely fail |
| `t35_customers_with_geolocation_match` | hard | geography, duplicate_join_trap, conditional_aggregate | likely fail |
| `t36_orders_with_multiple_payment_types` | medium | payments, duplicate_join_trap, aggregate | at risk |
| `t37_average_order_value` | hard | ambiguous_metric, aggregate, join | at risk |
| `t38_best_selling_product` | hard | ambiguous_metric, top_n, aggregate | at risk |
| `t39_average_delivery_time` | hard | ambiguous_metric, date_arithmetic, aggregate | at risk |
| `t40_active_customers_2018` | hard | ambiguous_metric, data_quality_trap, aggregate | likely fail |
| `t41_credit_card_installment_profile` | medium | payments, conditional_aggregate, ratio | likely pass |
| `t42_distinct_review_ids` | medium | reviews, data_quality_trap, aggregate | likely fail |
| `t43_delay_mentions_in_review_comments` | medium | reviews, data_quality_trap, aggregate | at risk |

Counts for the 28 new tasks: 15 likely fail, 10 at risk, 3 likely pass. The naive solver's 14 of 15 passes on v0 should drop well below that on v1 (a rough guess: 40-60%), and the suite should separate approaches that add schema grounding, a verifier or memory.

## Maintaining the suite

1. Add or edit `benchmarks/olist/tasks/<id>.json` (leave `expected_answer` empty or stale) and add a function to `CROSSCHECKS` (and `ALT_CROSSCHECKS` for alternatives) in `tests/eval/crosschecks.py`.
2. `DW_OLIST_DSN=postgresql://analyst_ro:analyst_ro@127.0.0.1:5455/dataworker uv run python -m dataworker.eval.gold fill`, then review the diff.
3. `uv run pytest -m "integration and olist" tests/eval` with `DW_OLIST_DSN`, `DW_OLIST_DATA_DIR` and, for the Spark-over-JDBC test, `EVAL_JDBC_URL` (needs Java 17 and the `spark` extra).
4. Offline tests (`tests/eval/test_tasks.py`: schema, unique ids, SQL portability, answers present and self-consistent, coverage thresholds) run in CI without a database.
