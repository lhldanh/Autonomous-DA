"""Which data source the CLI runs the agent on: Olist (Postgres over Spark JDBC) or NYC taxi.

Everything here is cheap to import and offline-testable; Spark is only touched by `connect`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataworker.eval.tasks import REPO_ROOT
from dataworker.text2sql import CatalogDescriptions, FewShotStore, SemanticLayer
from dataworker.text2sql.semantic import default_layer

DATASETS = ("olist", "nyc_taxi")
DEFAULT_DATASET = "olist"
DEFAULT_TAXI_ROOT = REPO_ROOT / "data" / "nyc_taxi" / "trips"
GIB = 1024**3
# the whole prepared table is 785 MB: 8 GiB is about ten full scans, well under the 50 GiB default
TAXI_SCAN_BUDGET_BYTES = 8 * GIB


def dataset_default() -> str:
    return os.environ.get("DATAWORKER_DATASET") or DEFAULT_DATASET


def data_root_default() -> Path:
    env = os.environ.get("NYC_TAXI_ROOT")
    return Path(env) if env else DEFAULT_TAXI_ROOT


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    workspace_id: str
    describe: str
    scan_budget_bytes: int | None  # None: keep the PipelineConfig default

    def descriptions(self) -> CatalogDescriptions:
        return (
            CatalogDescriptions.nyc_taxi()
            if self.name == "nyc_taxi"
            else CatalogDescriptions.olist()
        )

    def semantic(self) -> SemanticLayer:
        return SemanticLayer.nyc_taxi() if self.name == "nyc_taxi" else default_layer()

    def fewshot(self) -> FewShotStore | None:
        # the shipped examples are Olist SQL; they would mislead on the taxi table
        return None if self.name == "nyc_taxi" else FewShotStore.load()


def validate(name: str) -> str:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose one of {', '.join(DATASETS)}")
    return name


def dataset_spec(name: str, data_root: Path | None = None) -> DatasetSpec:
    validate(name)
    if name == "nyc_taxi":
        root = data_root or data_root_default()
        return DatasetSpec(
            name=name,
            workspace_id="nyc_taxi",
            describe=(
                f"data: NYC yellow taxi trips (Parquet, partitioned by year/month) at {root} "
                "via Spark local mode. This sends prompts containing schema text to the model "
                "and spends tokens."
            ),
            scan_budget_bytes=TAXI_SCAN_BUDGET_BYTES,
        )
    return DatasetSpec(
        name=name,
        workspace_id="olist",
        describe=(
            "data: Olist schema via Spark JDBC (read-only role). This sends prompts containing "
            "schema text to the model and spends tokens."
        ),
        scan_budget_bytes=None,
    )


def connect(spec: DatasetSpec, data_root: Path | None = None) -> Any:
    """The connector for `spec` (needs the `spark` extra)."""
    if spec.name == "nyc_taxi":
        from dataworker.eval.nyc_taxi import build_connector

        root = data_root or data_root_default()
        if not any(root.rglob("*.parquet")):
            raise FileNotFoundError(
                f"no Parquet files under {root}; build the table first "
                "(docs/nyc-taxi.md) or pass --data-root / NYC_TAXI_ROOT"
            )
        return build_connector(root)
    from dataworker.eval.cli import build_olist_connector

    connector, _desc = build_olist_connector()
    return connector
