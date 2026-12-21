# Eval: gold task set and runner

## Reported results

[PR #48](https://github.com/lhldanh/Autonomous-DA/pull/48) reports **121/129 correct (93.8%)**
for the pipeline and **113/129 (87.6%)** for the single-prompt solver on Olist. Both ran
43 tasks three times using the same comparator. The 6.2 percentage point difference is a
comparison of the two solvers within that experiment. Repeated trials share the same 43 tasks.

The [change set](https://github.com/lhldanh/Autonomous-DA/commit/bb88ada4458c69024829a6e1067519a5da925c19)
updated the planner, prompt, metric definitions, time-window checks and numeric comparison.
For example, the comparator accepts a month key such as `"201701"` against a numeric answer
while preserving leading zeros in identifiers such as `"01310"`. The PR publishes aggregate
and per-run scores. It does not isolate the effect of any single feature or include per-task records.

Earlier snapshots use different revisions and trial counts. The [v0 report](../benchmarks/results/baseline_v0.md)
covers 15 tasks. The first 43-task comparison has a [three-run baseline](../benchmarks/results/baseline_v1_naive.md)
and [one pipeline run](../benchmarks/results/baseline_v1_pipeline.md). The [follow-up](../benchmarks/results/baseline_v1_pipeline_fixed.md)
covers one pipeline run after the [initial fixes](pipeline-failure-analysis.md).
Use the [evaluation commands](../README.md#run-the-olist-evaluation) to collect paired results for the current revision.

## Gold task set (`benchmarks/olist/`)

v0 is t01..t15; v1 (ADA-233) grows it to 43 tasks with harder, more varied ones, see [gold-suite.md](gold-suite.md) for coverage, portable-SQL rules and expected baseline failures.

- `tasks/*.json`: one file per task, validated by `dataworker.eval.tasks.GoldTask`; `task.schema.json` is the generated JSON Schema (a test fails if it is stale).
- Fields: `question`, `categories`, `difficulty`, `reference_sql`, `expected_answer` (scalar or table), `comparison` rules (order sensitivity, column-order sensitivity, float tolerance, case), `expected_evidence` (tables, columns, filters, joins), `ambiguous_metric` / `trap` flags, `alternatives` + `expected_clarification` for ambiguous tasks, `trap_description`, `notes`, and `dataset.counts_sha256` (hash of `infra/olist_expected_counts.json`, the dataset version).
- Reference SQL is the portable subset: it runs unchanged on PostgreSQL (with `search_path=olist`) and as Spark SQL through the connector, which registers tables under their bare names.
- Execution accuracy compares the result set only; column names never matter. An ambiguous task credits a result matching any accepted interpretation and reports which one matched.

Maintain answers: `uv run python -m dataworker.eval.gold fill` runs every reference SQL against the real database (read-only role) and rewrites the answers; review the diff. Every answer is independently re-derived with polars from the raw CSVs in `tests/eval/crosschecks.py` (integration tests, need Postgres with Olist and `data/olist` or `DW_OLIST_DATA_DIR`).

## Runner

```bash
uv run python -m dataworker.eval --solver naive --runs 3     # or: make eval
```

Needs Postgres with Olist loaded, Java 17 (`JAVA_HOME`) and `.env` with `LLM_MODEL`/`LLM_API_KEY`. Generated SQL runs through `SparkJdbcConnector` as `analyst_ro` (`EVAL_JDBC_URL`, `EVAL_JDBC_USER`, `EVAL_JDBC_PASSWORD` override the dev defaults). Per-run records go to `benchmarks/results/<name>.jsonl` (git-ignored); `<name>.json` and `<name>.md` hold the summary. See [reported results](#reported-results) for the available snapshots.

Flags: `--solver naive|pipeline`, `--runs N` (default 3), `--tasks GLOB...` (task-id globs such as `t0*` or `t12_*`; plain ids still work), `--seed S` (shuffles task order inside each run, reproducibly, and is recorded in the result), `--judge` (see below), `--answer-source artifact|report` and `--clarification assume|ask|off` (pipeline solver). Offline commands: `python -m dataworker.eval compare a.json b.json` and `python -m dataworker.eval calibrate run.jsonl`.

New solvers implement `dataworker.eval.solvers.Solver` (`solve(task, run_id) -> SolverOutput` with SQL or a direct answer) and are registered in `dataworker.eval.cli.build_solver`.

## Pipeline solver (`--solver pipeline`)

`PipelineSolver` runs the full pipeline (understand, plan, execute, verify, report) once per gold task and scores it with the same comparator as the naive baseline. Connector and chat-model factory are constructor arguments, so tests run it offline with the pipeline fakes (`tests/eval/test_pipeline_solver.py`).

- Answer extraction is deterministic by default (`--answer-source artifact`): the result table the last executed plan step stored as an artifact, with DECIMAL cells turned back into numbers using the connector's recorded column types (a string column is never guessed to be numeric). If verification rejected the finding or no step finished, the run has no answer (`no_result_table`) and fails. `--answer-source report` instead reads the last markdown table of the final report; it is a heuristic and only sees the rows the report prints (first 5 per result), so multi-row tables mostly fail by design.
- Per run it records cost (with `--price-in/--price-out`), latency, tokens, LLM calls, executed steps, pipeline status, the report and the evidence table.
- Clarification is non-interactive. With `assume` (default) the pipeline never pauses: it applies each ambiguous term's default and the run records `clarified=true` plus the assumed defaults. With `ask` the run pauses at the question and stops (clarified, no answer, not correct). `off` disables the flow. For `ambiguous_metric` tasks the summary reports `clarified` and `correct` separately (clarified and correct, clarified but not correct, correct without clarifying): asking a question is never a pass, and a correct answer under an accepted interpretation is credited as before.
- The few-shot store used by the CLI drops any example whose question equals a gold task question, so the gold set cannot leak into prompts.

## Multi-run statistics

New summaries carry `schema_version: 2` and a `statistics` block (the existing keys are unchanged):

- per-task `pass_at_1` (passes / runs), sample stdev, `outcomes`, `flaky` (passed some runs but not all); `statistics.flaky_tasks` lists them;
- mean and stdev of per-run accuracy, Wilson 95% CI of accuracy over runs, accuracy of per-task majority outcomes with its own Wilson CI;
- cost per correct answer (needs pricing) and tokens per correct answer.

`compare a.json b.json` pairs tasks by id and prints a markdown table: both accuracies with CIs, then McNemar's exact test on per-task majority outcomes (a task passes when more than half its runs pass) and a paired bootstrap 95% CI of the mean pass-rate difference (tasks resampled with replacement, `--seed` default 0, `--bootstrap` resamples default 10000). It uses only per-task pass counts, so any result file works, including `baseline_v0.json`. Files without `schema_version` are version 1; unknown newer versions are refused.

### Statistics caveats

- Small N: with 15 to 50 tasks, intervals are wide and a McNemar test has little power. Treat a non-significant result as "unknown", not "no difference".
- Task correlation: repeated runs of one task are not independent samples, and tasks share tables and failure modes. The Wilson interval over runs ignores this and is too narrow; the majority-outcome interval and the task-level bootstrap are more informative for repeated trials, and even they assume tasks are a random sample of the questions you care about (they are hand-written).
- Few runs (N = 3) make pass rates coarse (0, 1/3, 2/3, 1) and the majority rule discards information.
- Do not compare files with different `task_set_sha256`, dataset hash or model settings without reading the warnings `compare` prints. Multiple comparisons across many variants inflate false positives.

## LLM judge (`--judge`, off by default)

An optional judge scores the pipeline's report quality with a versioned prompt (`judge-v1`). It is separate from execution accuracy: it is never used for `correct`, pass@1, the paired comparison or the headline number, and every output labels it as "llm_judge (report quality; not used for pass/fail)". The rubric has four true/false criteria: answers the question, numbers match the evidence, caveats stated, no unsupported claims. The judge sees only the question, the final report and the evidence table (the extracted result), in an isolated call with no gold answer, SQL, task metadata or other runs. Its reply must be one JSON object with exactly those keys and real booleans; one repair attempt is made, then the verdict is recorded as `invalid`. A failing judge never fails a run. `python -m dataworker.eval calibrate <name>.jsonl` (and the `judge` block of the summary) reports agreement and Cohen's kappa between "all four criteria good" and the execution-accuracy label on runs where both exist. Spot-check by hand before trusting it for anything.

## Learning-curve eval (ADA-316, `dataworker/eval/learning_curve.py`)

Library only (no CLI, no real runs yet). `run_learning_curve(env, train, held_out, rungs=, held_out_runs=)` trains each ablation rung on a fresh memory, then scores held-out tasks; the environment (`RungEnvironment.open(rung) -> RungRuntime`) supplies the solver, event sink, connector and manager, so it runs offline on fakes (`tests/eval/test_learning_curve.py`).

- Train (ADA-317): memory-train tasks run sequentially through `run_eval`, one run each; after each run the candidates it proposed are approved (human-review stand-in), so memory accumulates. Skipped for `none`.
- Held-out (ADA-318): a solver that must not write memory; the store is snapshotted before and after and any change is reported as `held_out_memory_writes` (hit counters are ignored). Train and held-out ids must not overlap.
- Metrics (ADA-319), held-out, paired with the `none` rung: `success_lift`, `mean_tokens` and `token_delta`, `repair_attempts_saved` (non-success `repair_attempt` events), `memory_hit_rate` (runs with a `memory_used` event), `harmful_memory_rate` (memory shown, run wrong, same task right without memory, over runs that saw memory). `curves` holds cumulative train accuracy, tokens and repairs per task.
- Rungs (ADA-320), nested kinds served: `none` (no memory), `semantic` (metric_definition, schema_fact, data_quirk, user_preference), `semantic+lessons` (+ caveat), `semantic+lessons+episodic` (+ query_pattern). `KindScopedManager` applies the filter.
