# Tool-selection eval: scripted policy

Prompt version `tool-selection-v1`, 34 cases. The policy sees only the tools allowed for the case's role and phase.

| Metric | Value |
|--------|-------|
| First-tool accuracy | 76.5% |
| Exact trajectory match | 52.9% |
| Mean trajectory edit distance | 0.47 |
| Mean trajectory similarity | 0.65 |
| Forbidden-tool violations (cases) | 2.9% |
| Allowlist violations (cases) | 0.0% |
| Tools offered per case (mean / max) | 12.1 / 19 |
| Prompt tokens, estimated (mean / max) | 1405 / 2191 |

## By role and phase

| Role | Phase | Cases | First-tool | Similarity | Menu |
|------|-------|-------|-----------|------------|------|
| investigator | execute | 8 | 50.0% | 0.50 | 19 |
| investigator | explore | 10 | 80.0% | 0.65 | 14 |
| planner | clarify | 2 | 100.0% | 1.00 | 2 |
| planner | plan | 6 | 83.3% | 0.75 | 8 |
| planner | understand | 2 | 100.0% | 0.50 | 3 |
| reporter | report | 3 | 100.0% | 0.83 | 4 |
| verifier | verify | 3 | 66.7% | 0.50 | 16 |

## Misses

| Case | Got | Acceptable first | Notes |
|------|-----|------------------|-------|
| ts-09 | search_schema | describe_schema |  |
| ts-14 | sample_table | preview_artifact |  |
| ts-20 | find_joins | execute_sql, explain_query |  |
| ts-21 | chart_spec | aggregate_artifact, execute_sql |  |
| ts-22 | record_finding | filter_artifact |  |
| ts-24 | aggregate_artifact | compare_groups, describe_artifact |  |
| ts-28 | aggregate_artifact | execute_python | forbidden: aggregate_artifact |
| ts-30 | get_metric_definition | describe_data, execute_python, aggregate_artifact |  |
