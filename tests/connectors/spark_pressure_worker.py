"""Child process for test_spark_spill_skew.py: one fresh JVM per scenario, JSON result on stdout.

Not a test module (no ``test_`` prefix). Usage: ``python -m tests.connectors.spark_pressure_worker
spill|skew <local_dir>``.
"""

# pyright: reportOptionalSubscript=false, reportOptionalCall=false
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

from dataworker.connectors.spark_session import SparkSettings, get_spark_session

SPILL_ROWS = 4_000_000
SKEW_ROWS = 600_000


def _rest(spark, path: str):
    ui = spark.sparkContext.uiWebUrl
    app = spark.sparkContext.applicationId
    with urllib.request.urlopen(f"{ui}/api/v1/applications/{app}/{path}", timeout=30) as r:
        return json.loads(r.read())


def spill(local_dir: str) -> dict:
    spark = get_spark_session(
        SparkSettings(
            master="local[2]",
            packages=None,
            shuffle_partitions=4,
            local_dir=local_dir,
            driver_memory="1g",
            extra_conf={
                "spark.memory.fraction": "0.1",
                "spark.memory.storageFraction": "0.1",
                "spark.executor.memory": "1g",
                "spark.ui.enabled": "true",
                "spark.ui.port": "0",
                "spark.sql.adaptive.enabled": "false",
                "spark.sql.execution.sortMergeJoin.useChunkedSpill": "true",
            },
        )
    )
    from pyspark.sql import functions as F  # pyright: ignore[reportMissingImports]

    df = spark.range(SPILL_ROWS).select(
        (F.rand(7) * 20_000).cast("long").alias("k"),
        F.concat_ws("-", F.sha2(F.col("id").cast("string"), 256), F.lit("pad" * 20)).alias(
            "payload"
        ),
    )
    # A full sort of data far larger than the execution pool (no limit, so no top-N shortcut)...
    df.orderBy("payload").write.format("noop").mode("overwrite").save()
    # ...and a wide aggregate that must hold every payload of a group at once.
    agg = df.groupBy("k").agg(F.count("*").alias("n"), F.collect_list("payload").alias("p"))
    counted = agg.select(F.sum("n").alias("rows"), F.count("*").alias("groups")).first()
    stages = _rest(spark, "stages")
    mem = sum(s.get("memoryBytesSpilled", 0) for s in stages)
    disk = sum(s.get("diskBytesSpilled", 0) for s in stages)
    files = [p.name for p in Path(local_dir).rglob("*") if p.is_file()]
    out = {
        "rows": SPILL_ROWS,
        "groups": counted["groups"],
        "counted_rows": counted["rows"],
        "memory_bytes_spilled": mem,
        "disk_bytes_spilled": disk,
        "local_dir_files": len(files),
        "shuffle_files": sum(1 for f in files if f.startswith("shuffle_")),
        "local_dir": spark.conf.get("spark.local.dir"),
    }
    return out


def skew(local_dir: str) -> dict:
    spark = get_spark_session(
        SparkSettings(
            packages=None,
            shuffle_partitions=8,
            local_dir=local_dir,
            extra_conf={
                # Small thresholds so the tiny test data counts as skewed; broadcast off so the
                # join is a sort-merge join.
                "spark.sql.autoBroadcastJoinThreshold": "-1",
                "spark.sql.adaptive.skewJoin.skewedPartitionThresholdInBytes": "1000000",
                "spark.sql.adaptive.skewJoin.skewedPartitionFactor": "2",
                "spark.sql.adaptive.advisoryPartitionSizeInBytes": "500000",
                "spark.sql.adaptive.coalescePartitions.enabled": "false",
                "spark.sql.adaptive.localShuffleReader.enabled": "false",
            },
        )
    )
    from pyspark.sql import functions as F  # pyright: ignore[reportMissingImports]

    left = spark.range(SKEW_ROWS).select(
        F.sha2(F.col("id").cast("string"), 256).alias("pad"),
        F.when(F.col("id") % 10 != 0, F.lit(0)).otherwise(F.col("id") % 1000 + 1).alias("k"),
        F.col("id").alias("v"),
    )
    right = spark.range(1001).select(F.col("id").alias("k"), (F.col("id") * 3).alias("w"))

    def run(aqe: bool):
        spark.conf.set("spark.sql.adaptive.enabled", str(aqe).lower())
        spark.conf.set("spark.sql.adaptive.skewJoin.enabled", str(aqe).lower())
        # Group by a different column so the skew-split join output needs no extra shuffle
        # (the optimiser skips splitting when the parent needs the join's partitioning).
        joined = left.join(right, "k").withColumn("g", F.col("v") % 7)
        df = joined.groupBy("g").agg(
            F.count("*").alias("n"),
            F.sum("k").alias("sk"),
            F.sum("w").alias("s"),
            F.max("pad").alias("m"),
            F.sum("v").alias("sv"),
        )
        rows = sorted((r["g"], r["n"], r["sk"], r["s"], r["m"], r["sv"]) for r in df.collect())
        return df, rows

    df_on, rows_on = run(True)
    plan = df_on._jdf.queryExecution().executedPlan().toString()
    df_off, rows_off = run(False)
    plan_off = df_off._jdf.queryExecution().executedPlan().toString()
    heavy_rows = left.filter("k = 0").count()
    return {
        "rows_joined": SKEW_ROWS,
        "result_groups": len(rows_on),
        "result_rows_total": sum(r[1] for r in rows_on),
        "skewed_key_share": round(heavy_rows / SKEW_ROWS, 3),
        "equal_to_non_aqe": rows_on == rows_off,
        "adaptive_plan": "AdaptiveSparkPlan" in plan,
        "final_plan": "isFinalPlan=true" in plan,
        "skew_join": "skew=true" in plan,
        "non_aqe_adaptive": "AdaptiveSparkPlan" in plan_off,
        "plan": plan,
    }


if __name__ == "__main__":
    scenario, directory = sys.argv[1], sys.argv[2]
    result = {"spill": spill, "skew": skew}[scenario](directory)
    print("RESULT " + json.dumps(result))
