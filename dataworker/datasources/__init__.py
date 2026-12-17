"""User data sources: uploaded files turned into read-only tables (no user code is executed)."""

from dataworker.datasources.ingest import IngestError, IngestLimits, IngestResult, ingest_file
from dataworker.datasources.registry import DataSource, DataSourceRegistry, TableMeta

__all__ = [
    "DataSource",
    "DataSourceRegistry",
    "IngestError",
    "IngestLimits",
    "IngestResult",
    "TableMeta",
    "ingest_file",
]
