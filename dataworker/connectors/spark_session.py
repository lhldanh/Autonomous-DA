"""One shared, warm SparkSession per process with FAIR scheduler pools (ADA-361).

pyspark is imported lazily so unit tests and CI (no ``spark`` extra) can import this package.
Call ``init_spark_session`` once at application startup with the full config (including the
JDBC driver). Afterwards ``get_spark_session()`` returns that session. Spark fixes its config at
creation, so asking for a *different* explicit config later raises instead of being silently
ignored (that used to make a connector fail with ``ClassNotFoundException`` depending on who
created the session first).
"""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from pyspark.sql import SparkSession  # pyright: ignore[reportMissingImports]

DEFAULT_POOL = "default"
# Pool used by interactive/investigator queries; further pools are created on demand by Spark
# (FAIR mode creates an unknown pool with weight 1, minShare 0).
INVESTIGATOR_POOL = "investigators"


class SparkSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DW_SPARK_", env_file=".env", extra="ignore")

    master: str = "local[*]"
    app_name: str = "dataworker"
    driver_memory: str | None = None
    shuffle_partitions: int = 64
    # Spill/shuffle directory (spark.local.dir). Env: DW_SPARK_LOCAL_DIR or SPARK_LOCAL_DIR.
    # Unset: a fresh per-run directory under the system temp dir (see resolve_local_dir).
    local_dir: str | None = Field(
        default=None,
        validation_alias=AliasChoices("local_dir", "DW_SPARK_LOCAL_DIR", "SPARK_LOCAL_DIR"),
    )
    # JDBC driver: Maven coordinates (needs network on first run) and/or a local jar path.
    packages: str | None = "org.postgresql:postgresql:42.7.4,com.mysql:mysql-connector-j:9.1.0"
    jars: str | None = None
    extra_conf: dict[str, str] = Field(default_factory=dict)


def resolve_local_dir(configured: str | None) -> str:
    """The spark.local.dir to use: the configured directory, or a new per-run temp directory.

    A configured directory is created if missing and must be writable, so a bad path fails at
    startup rather than in the middle of a shuffle.
    """
    if not configured:
        return tempfile.mkdtemp(prefix="dw-spark-local-")
    path = Path(configured).expanduser()
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=path):
            pass
    except OSError as exc:
        raise ValueError(
            f"Spark local dir {str(path)!r} is not a writable directory: {exc}"
        ) from exc
    return str(path)


_lock = threading.Lock()
_session: SparkSession | None = None
_session_config: dict[str, object] | None = None


def init_spark_session(settings: SparkSettings | None = None) -> SparkSession:
    """Create the shared session at startup. Raises if it already exists with another config."""
    return get_spark_session(settings or SparkSettings())


def get_spark_session(settings: SparkSettings | None = None) -> SparkSession:
    global _session, _session_config
    with _lock:
        if _session is not None:
            if settings is not None and settings.model_dump() != _session_config:
                raise RuntimeError(
                    "SparkSession already exists with a different config; create it once at "
                    "startup with init_spark_session() (or stop_spark_session() first)"
                )
            return _session
        try:
            from pyspark.sql import SparkSession  # pyright: ignore[reportMissingImports]
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise RuntimeError("PySpark is not installed; install the 'spark' extra") from exc

        s = settings or SparkSettings()
        _session_config = s.model_dump()
        builder = (
            SparkSession.builder.master(s.master)  # type: ignore[attr-defined]
            .appName(s.app_name)
            .config("spark.scheduler.mode", "FAIR")
            .config("spark.sql.adaptive.enabled", "true")
            .config("spark.sql.shuffle.partitions", str(s.shuffle_partitions))
            # No Hive metastore or persistent catalog: nothing write-capable to target.
            .config("spark.sql.catalogImplementation", "in-memory")
            .config("spark.ui.enabled", "false")
        )
        if s.driver_memory:
            builder = builder.config("spark.driver.memory", s.driver_memory)
        builder = (
            builder.config("spark.local.dir", resolve_local_dir(s.local_dir))
            .config("spark.sql.adaptive.skewJoin.enabled", "true")
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        )
        if s.packages:
            builder = builder.config("spark.jars.packages", s.packages)
        if s.jars:
            builder = builder.config("spark.jars", s.jars)
        for key, value in s.extra_conf.items():
            builder = builder.config(key, value)
        _session = builder.getOrCreate()
        return _session


def stop_spark_session() -> None:
    """Stop the shared session (process shutdown and tests only)."""
    global _session, _session_config
    with _lock:
        if _session is not None:
            _session.stop()
            _session = None
        _session_config = None
