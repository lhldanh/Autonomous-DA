# Spark standalone cluster in Docker (stretch)

`infra/compose.spark.yaml`: one master and two workers (2 cores, 2 GB each by default,
`SPARK_WORKER_CORES` / `SPARK_WORKER_MEMORY`), image `apache/spark:4.3.0-java17`, matching the
PySpark in `uv.lock`. The partitioned data is mounted read-only at `/data/taxi` in every container.

```bash
export TAXI_DIR=$PWD/data/nyc_taxi/trips
docker compose -p dwspark -f infra/compose.spark.yaml up -d      # master UI on :8080
docker build -t dataworker-api -f infra/Dockerfile .
docker run --rm --network dwspark_default --hostname dw-driver \
  -v $TAXI_DIR:/data/taxi:ro -v $PWD/benchmarks:/app/benchmarks:ro \
  -e DW_SPARK_MASTER=spark://spark-master:7077 \
  -e 'DW_SPARK_EXTRA_CONF={"spark.driver.host":"dw-driver","spark.driver.bindAddress":"0.0.0.0","spark.executor.memory":"1500m","spark.cores.max":"4"}' \
  dataworker-api python -m dataworker.eval.nyc_taxi measure --root /data/taxi
```

The driver runs in a container on the cluster network because executors must reach it
(`spark.driver.host`).

## Reading the partitioned taxi data through the cluster (ADA-339)

Same seven tasks as `nyc-taxi.md`, 2 workers x 2 cores, AQE off:

| task | seconds | files | bytes |
|---|---|---|---|
| n01 trips per month | 3.32 | 12 | 785.4 MB |
| n02 avg total by payment type | 2.31 | 12 | 785.4 MB |
| n03 top pickup zones | 0.97 | 12 | 785.4 MB |
| n04 peak hour revenue | 2.07 | 12 | 785.4 MB |
| n05 tip rate, one month | 0.31 | 1 | 67.9 MB |
| n06 long-trip share by month | 1.04 | 12 | 785.4 MB |
| n07 busiest day | 1.17 | 12 | 785.4 MB |

One cold run each, so the first query pays cluster start-up. Partition pruning is unchanged
(n05 reads 1 of 12 files).

## Shuffle partitions and AQE (ADA-340)

Best of three warm runs, seconds:

| AQE | shuffle partitions | n01 | n03 | n07 |
|---|---|---|---|---|
| on | 8 | 0.40 | 0.37 | 0.80 |
| on | 64 | 0.25 | 0.33 | 0.77 |
| on | 200 | 0.22 | 0.30 | 0.75 |
| off | 8 | 0.24 | 0.29 | 0.74 |
| off | 64 | 0.39 | 0.39 | 0.82 |
| off | 200 | 0.65 | 0.53 | 0.95 |

As in local mode the differences are small at 38M rows; AQE off with 200 partitions is again the
slowest. A 4-core cluster on one laptop does not beat local mode here (the cold runs are slower);
it is there to exercise the cluster path, not to speed this data set up.

## Spill and skew (ADA-372, ADA-373)

Session config (`dataworker/connectors/spark_session.py`): `spark.sql.adaptive.enabled`,
`spark.sql.adaptive.skewJoin.enabled` and `spark.sql.adaptive.coalescePartitions.enabled` are set
to `true` explicitly (they are also Spark 4's defaults). `spark.local.dir` comes from
`DW_SPARK_LOCAL_DIR` or `SPARK_LOCAL_DIR`; unset, each process gets a fresh `dw-spark-local-*`
directory under the system temp dir. A configured directory is created if missing and must be
writable, otherwise session creation fails with a clear error. On the cluster set it per worker
(`SPARK_LOCAL_DIRS`) to a volume with room for the shuffle data.

Both checks live in `tests/connectors/test_spark_spill_skew.py` (`integration` marker, each in a
fresh JVM via `spark_pressure_worker.py`), run on a laptop with Java 17:

| check | setup | result |
|---|---|---|
| spill | `local[2]`, 1 GB heap, `spark.memory.fraction=0.1`; full sort of 4M rows x ~190 B payload, then a 20,000-group `collect_list` | succeeded; `memoryBytesSpilled` 587,200,320 (560 MiB), `diskBytesSpilled` 260,484,808 (248 MiB) from the Spark status REST; 18 shuffle files, all under the configured dir |
| skew | 600,000 rows, 90% on one key, joined to 1,001 keys; broadcast off; `skewedPartitionThresholdInBytes` 1 MB, factor 2, `advisoryPartitionSizeInBytes` 500 KB | final plan `isFinalPlan=true`, `SortMergeJoin(skew=true)` with an `AQEShuffleRead skewed` side; 7 result groups, 600,000 rows, equal to the AQE-off result |

Findings: with the default 64 MB/5x thresholds this test data never counts as skewed, so the
thresholds are lowered in the test only. AQE does not split a skewed join when the parent
operator needs the join's partitioning (an aggregate on the join key): the final plan then keeps
a plain `SortMergeJoin`, so group by a different column or accept the skew there. `executor.memory`
has no effect in local mode; the heap is `spark.driver.memory`.
