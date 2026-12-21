# Why the pipeline scored below the naive solver (baseline_v1)

This analysis covers the first v1 runs, before the [three-trial comparison](eval.md#reported-results).

Data: `baseline_v1_pipeline` (60.5%, 26/43, 1 run, Wilson 95% CI [45.6%, 73.6%]) against
`baseline_v1_naive` (79.8%, 103/129, 3 runs). The per-run records (question, SQL, answer, report)
were read from the JSONL dumps of both runs. One run per task is noisy: a difference of a few
tasks is within the interval, so the buckets below are diagnoses of individual failures, not
statistical claims.

Mean executed steps was 1.02: the planner almost always wrote a single SQL step, so the
extra machinery (plan, verify, retry) mattered through three paths only: what the planner/SQL
model was shown (schema), what verification rejected, and what the planner could emit.

## Buckets (17 failed runs)

| bucket | n | real pipeline bug? | fixed here |
|---|---|---|---|
| A. Schema slice pruned a needed table/column | 3 | yes (context) | yes |
| B. L1 verification rejected a correct result and the retry made it worse | 3 | yes (verification) | yes |
| C. Planner output rejected (`pipeline_error`) | 1 | yes (prompt never states the limit) | yes (cause inferred, see note) |
| D. Comparator/gold type mismatch (`YYYYMM` text vs number) | 2 (+t21, t24 once their other bug is fixed) | no (shared with naive) | no (not touched by design) |
| E. Answer shape: extra column / long vs wide rows | 3 | partly (prompt) | prompt rule added, not effective |
| F. Metric default or clarification assumption differs from the gold primary | 3 | policy | no |
| G. Model weakness / interpretation | 2 | no | no |

## Task -> bucket -> evidence

| task | bucket | evidence (from the run record) | naive |
|---|---|---|---|
| t16_sp_buyers_out_of_state_sellers_top_categories | A | report: "the schema cannot restrict customers to SP or sellers to outside SP"; SQL has no customers/sellers join, 74 rows, `LIMIT 100`. The linker kept 4 tables (orders, order_items, products, translation) and dropped customers and sellers | 3/3 |
| t26_second_order_within_90_days | A | hypothesis: "customer_unique_id is not an available column"; SQL grouped by `customer_id`, returned one column | 3/3 |
| t39_average_delivery_time | A | finding: "The available schema does not include order_status"; SQL has no status filter | 2/3 |
| t04_monthly_orders_2017 | B | caveat: "time_window: SQL filter [2017-01-01, 2018-01-01) does not cover the claimed period [2017-01-01, 2018-01-02)"; the claim said "to 2018-01-01 (exclusive)" (clipped to "(e...") and the rerun widened the filter to `< '2018-01-02'` (January 874 vs 800) | 3/3 |
| t21_monthly_item_revenue_mom_growth_2017 | B (+D) | caveat: "numeric_sanity: share/percent column 'growth_pct' ... is outside 0..100% (min -26.5, max 109.51)"; the rerun wrapped growth in `BETWEEN 0 AND 100 ... ELSE NULL`, so 6 of 12 growth values became NULL | 0/3 |
| t34_same_state_fulfilment_top_states | B | caveat: "shares in 'same_state_seller_pct' sum to 116.3%, above 100%" (a per-state rate, not a partition); the rerun divided by the grand total (SP 32.15 vs 76.27) | 3/3 |
| t24_three_month_moving_average_orders | C | `pipeline_error: PlanningError: planner output invalid after one repair attempt`; the validator caps description/statement/evidence at 300 characters and the planner prompt never said so (other plans in the same run reached 294) | 0/3 |
| t22_cumulative_delivered_orders_by_month | D | SQL correct (20 rows, same counts); the month is `'201701'` (text) and the gold column is the number 201701. The comparator deliberately keeps numeric-looking strings as strings | 0/3 |
| t25_2017_cohort_next_month_retention | D | cohort counts equal the gold (717/2, 1628/3, ...); only the month column is text | 0/3 |
| t29_p90_delivery_days_top_states | E | `column count 3 != expected 2`: extra `delivered_orders` helper column; values equal the gold except RS 26 vs 25 in one run | 2/3 |
| t38_best_selling_product | E | `expected a single value, got 1 rows x 2 cols`: `product_id` plus `item_count` | 0/3 |
| t35_customers_with_geolocation_match | E | `row count 2 != expected 1`: long format (`matches`/`does_not_match` rows) instead of two columns; counts correct (99163/278) | 3/3 |
| t12_total_revenue_2017 | F | assumption `revenue = revenue_incl_freight (assumed default)`; 7,090,569.24 includes freight and excludes canceled/unavailable; gold primary is 6,921,535.24 | 0/3 |
| t37_average_order_value | F | per-order payment totals excluding canceled/unavailable (160.27) vs gold 159.83 | 0/3 |
| t15_top_sellers_by_sales | F | "orders not canceled or unavailable" from the metric definition; the question names no status filter and the gold counts all statuses (229,237.63 vs 229,472.63) | 3/3 |
| t30_states_with_most_sla_breaches | G | `DATEDIFF(delivered, estimated) > 5` counts whole days, the gold compares the timestamp with estimated + 5 days (CE 10.24 vs 11.10) | 1/3 |
| t43_delay_mentions_in_review_comments | G | model deduplicated reviews to "latest per order" because the table description advises it for per-order analysis; the question counts review rows (479 vs 481) | 3/3 |

### Interpretation of the initial results

* t24's root cause is inferred, not observed: the eval record only keeps the exception text.
  The 300-character limit is real and descriptions in the same run were up to 294 characters, but
  the failing reply was not stored.
* Buckets E-G are model/policy effects. They are listed so the remaining gap is not blamed on bugs
  that were not found. Bucket F is a policy question (the semantic layer's governed definition
  versus the gold primary), not something to special-case.
* Known limitation left in place: a day written with `>=`/`>` in a claim is still read as a
  one-day window, so `time_window` can emit a harmless WARN ("wider than the claimed period",
  seen on t24). It no longer rejects.
* Naive solves A, B, C tasks because it has the whole schema and none of the checks or the retry.

## Fixes (all general, none keyed to a task)

| bucket | change | regression test |
|---|---|---|
| A | `SchemaLinker.link_for_prompt(step, objective)` links the step **and** the objective and keeps the whole schema (all tables and columns, with descriptions, relevance-ordered) when it has at most `full_schema_max_columns` (150) columns; bigger schemas get the union of the slices. `PipelineParts.schema_for` uses it. Planner and repair prompt schema caps raised 6,000 -> 10,000 characters so the whole schema is not cut | `test_link_for_prompt_*` (tests/text2sql), `test_sql_and_planner_prompts_see_the_whole_small_schema_not_a_pruned_slice` (tests/pipeline) |
| B | `numeric_sanity`: signed percent columns (growth, change, delta, ...) are exempt from the 0..100 range; the "must sum to at most 100%" rule only applies to share-of-total columns (share, proportion, fraction, of_total), not per-group rates. `time_window`: an ISO day named as an exclusive bound (`< d`, `before d`, `d (exclusive)`, including the clipped `(e...`) ends the period without belonging to it | `growth-pct-signed`, `per-group-rate-sums-past-100`, `rate-over-100-still-fails`, `window-*` cases in tests/verification |
| C | Planner prompt (`plan-v3`) states the 300-character limit of description/statement/evidence and the repair turn repeats it | `test_prompts_state_the_text_length_limit_the_validator_enforces` |
| E | Text-to-SQL prompt (`t2s-spark-v2`): "select exactly the columns the question asks for, no helper columns" | golden prompt files |

The comparator, gold answers and answer extraction were not changed. The pipeline still plans,
executes and verifies (executed steps per run unchanged at 1.02).

## Results

See `benchmarks/results/baseline_v1_pipeline_fixed.md` (43 tasks, 1 run) against
`baseline_v1_pipeline.md`:

| run | accuracy | Wilson 95% CI |
|---|---|---|
| baseline_v1_pipeline (before) | 60.5% (26/43) | [45.6%, 73.6%] |
| baseline_v1_pipeline_fixed (after) | 69.8% (30/43) | [54.9%, 81.4%] |

Per task, before -> after: t04, t16, t26, t29, t34 fixed; t41 regressed (see below). The intervals overlap heavily: with one run per task the improvement is
indicative, not proven. The 17-task re-run on the failing set (`pipeline_fix_check`, run before
the last `time_window` refinement) went from 0/17 to 5/17.

Still failing and why: t12/t37/t15 (policy defaults, F), t21/t22/t24/t25 (month as text vs number,
D; the t21 and t24 values are now right), t24 (the plan is valid now and the SQL and numbers match the gold; the month column is text, so D), t30/t43
(model, G), t35/t38 (answer shape, E), t39 (model: whole-day difference, 12.50 vs 12.56), t41
(regression, see below).

## Side effect on t41 and run-to-run noise

t41 (credit card installment profile) passed before and failed 4/4 after (the full run plus 3
extra runs): the question says "payment value", which resolves the governed metric
`payment_value` (`filters: o.order_status NOT IN ('canceled', 'unavailable')`), and the
SQL prompt says to follow metric definitions exactly. Before, the pruned slice did not contain
`orders`, so the model could not apply that filter and passed by accident. With the whole schema
visible it applies the filter (20.99 vs the gold 21.00). That is bucket F (the semantic layer's
default against a gold that counts all statuses), not a pipeline bug, and it was left alone
rather than editing the metric to fit one task.

Extra runs after the fixes (3 runs each, `--runs 3`, not committed): t41 0/3, t35 0/3, t29 1/3.
t35 also failed in the original run (long format), and passed in one of the two single runs after
the fix, i.e. it is model variance (naive 3/3). The 69.8% is one sample; the true accuracy of
this configuration could plausibly sit anywhere in the interval above.
