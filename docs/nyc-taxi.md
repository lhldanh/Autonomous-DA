# NYC Yellow Taxi (scale benchmark source)

One year of the NYC TLC yellow-taxi trip records (2023, 12 monthly files) as a partitioned Parquet
table for the scan-heavy tasks. The data is public (NYC TLC open data) and stays under `data/`,
which is git-ignored.

## Build

```bash
mkdir -p data/nyc_taxi/raw   # yellow_tripdata_2023-01.parquet .. 2023-12.parquet from the TLC site
python -m dataworker.eval.nyc_taxi prepare --raw data/nyc_taxi/raw --out data/nyc_taxi/trips
python -m dataworker.eval.nyc_taxi check   --root data/nyc_taxi/trips
python -m dataworker.eval.nyc_taxi fill    --root data/nyc_taxi/trips
python -m dataworker.eval.nyc_taxi measure --root data/nyc_taxi/trips
python -m dataworker.eval.nyc_taxi tune    --root data/nyc_taxi/trips
```

`prepare` writes `year=YYYY/month=MM/part-0.parquet` with a fixed snake_case schema and drops
rows whose pickup time is outside the file's month.

| | |
|---|---|
| raw files | 12, 635.7 MB |
| table on disk | 785.4 MB (12 partitions) |
| rows kept / dropped | 38,309,496 / 730 |

## Partition pruning (ADA-162)

`EXPLAIN FORMATTED` for `WHERE year = 2023 AND month = 6` lists the filters under
`PartitionFilters`; the executed scan reads 1 of 12 files (67.9 MB of 785.4 MB). Covered by an
integration test on a 3-month table (1 file for one month, 3 for all).

## Scan-heavy tasks (ADA-173)

Seven tasks in `benchmarks/nyc_taxi/tasks/` use the gold-task schema (`dataset.name = nyc_taxi`).
Expected answers come from the reference SQL on Spark; `n01` and `n05` were re-computed
independently with pyarrow and match.

Local run (Apple laptop, Spark local mode, 4 GB driver, AQE off for the scan metrics). `bytes`
is the size of the files the scan opened, not the bytes decoded after column pruning.

| task | seconds | files | bytes |
|---|---|---|---|
| n01 trips per month | 1.38 | 12 | 785.4 MB |
| n02 avg total by payment type | 1.25 | 12 | 785.4 MB |
| n03 top pickup zones | 0.61 | 12 | 785.4 MB |
| n04 peak hour revenue | 1.39 | 12 | 785.4 MB |
| n05 tip rate, one month | 0.25 | 1 | 67.9 MB |
| n06 long-trip share by month | 0.85 | 12 | 785.4 MB |
| n07 busiest day | 0.87 | 12 | 785.4 MB |

Peak resident size of the Spark JVM over the suite: 1,950 MB.

## Spark settings (ADA-371, ADA-374)

Best of three warm runs, seconds, on three group-by tasks:

| AQE | shuffle partitions | n01 | n03 | n07 |
|---|---|---|---|---|
| on | 8 | 0.21 | 0.23 | 0.50 |
| on | 64 | 0.13 | 0.22 | 0.44 |
| on | 200 | 0.12 | 0.28 | 0.42 |
| off | 8 | 0.11 | 0.19 | 0.45 |
| off | 64 | 0.16 | 0.24 | 0.45 |
| off | 200 | 0.27 | 0.35 | 0.48 |

At 38M rows and low-cardinality group-bys the settings barely matter; AQE off with 200 partitions
is the only clearly slower cell. The default of 64 with AQE on stays. Spill under memory pressure (ADA-372) and skew on a join-heavy query (ADA-373) are in
`spark-cluster.md`. Not measured here: 100M+ rows (needs the 2-3 year data set).

## Running the agent on it

```bash
uv sync --all-groups --extra spark --extra llm
export LLM_MODEL=<model> LLM_API_KEY=<key>
uv run python -m dataworker.cli run "Which pickup zones had the most trips in June 2023?" \
    --dataset nyc_taxi --yes --trace            # --data-root PATH or NYC_TAXI_ROOT to move the table
```

`--dataset nyc_taxi` (env `DATAWORKER_DATASET`) swaps in:

| | |
|---|---|
| connector | `SparkFilesConnector` over `--data-root` (default `data/nyc_taxi/trips`), table `trips`, Spark local mode with the benchmark's session (4 GB driver, no JDBC packages) |
| catalog | `CatalogDescriptions.nyc_taxi()`: every column of the prepared schema plus `year`/`month`, units, `payment_type` and rate codes, the hint to filter on year and month, and the data quirks (negative fares, zero-distance trips, outliers) |
| semantic layer | `dataworker/text2sql/data/nyc_taxi_metrics.json`: revenue (`total_amount`), trip count, average fare, tip rate (credit-card trips only), average tip, distance and duration |
| few-shot | none (the shipped examples are Olist SQL) |
| memory workspace | `nyc_taxi` |
| scan budget | 8 GiB per run (the table is 785 MB, so about ten full scans) instead of 50 GiB; `--scan-budget-gib` or `PIPELINE_SCAN_BUDGET_BYTES` wins |

The run store is still Postgres (`make up && make migrate`); the taxi data itself needs no
database. Not run in CI: tests use fakes.

## Scale curve (ADA-246)

Same three queries over the first 1, 3, 6 and 12 months (`scale` command), one cold run each,
AQE off. The first query pays the JVM warm-up, so single numbers are not monotone in size; the
files and bytes columns are exact.

| months | rows | files | bytes | seconds (zone / hour / days) |
|---|---|---|---|---|
| 1 | 3,066,718 | 1 | 62.8 MB | 0.74 / 0.45 / 0.41 |
| 3 | 9,384,195 | 3 | 191.3 MB | 0.65 / 0.71 / 0.50 |
| 6 | 19,493,142 | 6 | 398.3 MB | 0.26 / 0.57 / 0.55 |
| 12 | 38,309,496 | 12 | 785.4 MB | 0.30 / 0.90 / 0.93 |

Spark JVM resident size grew to 2,148 MB over the whole run. Not covered: comparing the agent
with and without scale-awareness (ADA-247), which needs real model runs.
