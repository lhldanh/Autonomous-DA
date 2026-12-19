# Real runs

Runs with the real model (`gpt-6-luna` through the OpenAI API) on the Olist PostgreSQL schema and the NYC taxi Parquet table (2023, 38.3M rows). All core flags on (`fanout`, `orchestrator_tools`, `verifier_agent`, `critic`, `plan_critique`, `stuck_detection`, `scratchpad`, `tool_retrieval`; `synthesis` from the b4 batch; `memory`, `reflect`, `brief_memory` in b5 and b6), Docker sandbox, CLI `python -m dataworker.cli run -y`. These open-ended runs use manual SQL spot checks. The [43-task benchmark](eval.md#reported-results) measures execution accuracy separately.

| batch | runs | complete | partial | median seconds | median tokens |
|---|---|---|---|---|---|
| real_02-06 (one question, fixes between runs) | 5 | 2 | 3 | 109 | 138k |
| b1-b3 (18 questions, before the verification fixes) | 18 | 12 | 6 | 230 | 225k |
| b4-b6, b8 (Olist, synthesis on) | 14 | 14 | 0 | 173 | 174k |
| b7 (NYC taxi, 38.3M rows) | 4 | 4 | 0 | 214 | 171k |

`partial` means the run ended with a partial report (replan or token budget used up) instead of a full one. The batches ran in this order, with fixes merged between them, so the later rows run newer code.

## What each batch exposed (all fixed and merged)

| batch | defects |
|---|---|
| real_02-06 | JDBC port default, tool retrieval dropped `execute_sql`, no sandbox for `execute_python`, derived-artifact dialect crash, critic judged against the whole objective, a step with a finding counted as failed, investigator token grants below 3 model calls |
| b1-b2 | `numeric_sanity` rejected per-row rates, `time_window` mis-parsed explicit end dates, unhelpful tool errors, claim length limit, duplicate findings per step, sandbox blocked `ctypes` imported by numpy |
| b3 | planner did not know the statistics tools, verifier did not know the table names |
| b4 | reports had no direct answer (the verified Answer section was added) |
| b5-b6 | the verifier compared the `95%` of a 95% CI as a result; the memory veto then deprecated a correct memory |
| b7 | the Answer saw 5 rows of a 12-row table |
| api | artifact list was always empty for real runs |

## Repeat and cross-check

| check | result |
|---|---|
| same question three times (b8) | same five states and rates, review gap 0.254 in all three; confidence label differed (high, high, low) |
| top 5 categories by delivered revenue (b1_1) vs direct SQL | health_beauty 1,412,089.53 in both |
| worst late-delivery state (b8) vs direct SQL | AL 23.93% (397 orders) in both |
| late orders among delivered with both dates (real_03) vs direct SQL | 7,826 by SQL on `order_status = 'delivered'`; the run used delivered orders with both dates and reviews, 7,661 |

## Known limits

- The price table has no entry for `gpt-6-luna`, so dollar cost is not computed; set `LLM_PRICES` to enforce `max_cost_usd`.
- Token use per run: 41k to 522k; open-ended questions ("what drives cancellations") are the expensive ones.
- A cancelled run can record one late model-call event after the `cancelled` event.
- The confidence label is not stable across repeats of the same question.
