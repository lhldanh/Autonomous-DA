"""API settings, read from the environment (``DEMO_REPLAY_ONLY``, ``CORS_ORIGINS``, ...)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from dataworker.observability import trace_id_for_run

_HTTP_ORIGIN = re.compile(r"https?://[A-Za-z0-9.:\[\]-]+(/[A-Za-z0-9._~/-]*)?")
_PROJECT_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_CSP_SOURCE = re.compile(r"(https?|wss?)://[A-Za-z0-9.*:\[\]-]+")


class ApiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    demo_replay_only: bool = False  # public demo: POST /runs, cancel, answer, resume return 403
    cors_origins: str = ""  # comma-separated origins; empty = CORS disabled
    # extra `connect-src` origins of the console's Content-Security-Policy (space/comma separated),
    # for a console that calls an API on another origin (`?api=`); empty = same origin only
    csp_connect_src: str = ""
    max_objective_chars: int = Field(default=2000, ge=1, le=10_000)
    rate_limit_per_minute: int = Field(default=10, ge=1)  # POST /runs, per client IP
    trust_forwarded_for: bool = False  # honour X-Forwarded-For (only behind a trusted proxy)
    sse_heartbeat_s: float = Field(default=15.0, gt=0)
    sse_poll_s: float = Field(default=0.5, gt=0)
    sse_max_s: float = Field(default=3600.0, gt=0)  # a stream is closed after this long
    # concurrent SSE streams (SEC-10): beyond either cap a new stream is a 429 with Retry-After
    sse_max_streams: int = Field(default=32, ge=1)  # all clients
    sse_max_streams_per_client: int = Field(default=4, ge=1)
    sse_retry_after_s: int = Field(default=5, ge=1)
    artifact_preview_rows: int = Field(default=20, ge=1)
    artifact_preview_max_rows: int = Field(default=100, ge=1)
    artifacts_dir: Path = Path(".dataworker/artifacts")
    # artifact backend: local files, or any S3-compatible bucket (MinIO, `pip install .[s3]`)
    artifact_backend: Literal["local", "s3"] = "local"
    s3_endpoint_url: str = ""  # empty = AWS; MinIO: http://minio:9000
    s3_bucket: str = ""
    s3_prefix: str = "artifacts/"
    s3_region: str = "us-east-1"
    s3_access_key: str = ""
    s3_secret_key: SecretStr = SecretStr("")
    s3_create_bucket: bool = False
    # code execution: "none" leaves execute_python off; "docker" runs each call in a throwaway
    # container (build the image: docker build -t dataworker-sandbox infra/sandbox)
    sandbox_backend: Literal["none", "docker"] = "none"
    sandbox_image: str = "dataworker-sandbox:latest"
    max_concurrent_runs: int = Field(default=4, ge=1)
    # replay demo (DEMO_REPLAY_ONLY=1), see docs/replay.md
    replay_fixtures_dir: Path = Path("demo/fixtures")
    replay_max_fixture_bytes: int = Field(default=2 * 1024 * 1024, ge=1024)
    replay_max_sessions: int = Field(default=50, ge=1)  # unfinished replays, all clients
    replay_max_sessions_per_client: int = Field(default=3, ge=1)
    replay_session_ttl_s: float = Field(default=1800.0, gt=0)
    memory_admin_token: str = ""  # MEMORY_ADMIN_TOKEN; empty = the /memory review API is off (403)
    memory_rate_limit_per_minute: int = Field(default=60, ge=1)  # all /memory routes, per client
    max_request_bytes: int = Field(default=16_384, ge=256)  # request body cap (replay mode)
    # uploaded data sources (CSV / Excel / SQLite files; never SQL scripts). Off by default; never
    # available in replay-only mode. A non-empty token is then required in `X-Datasources-Token`.
    datasources_enabled: bool = False
    datasources_token: str = ""
    datasources_dir: Path = Path(".dataworker/datasources")
    # live read-only connections to PostgreSQL/MySQL. Needs a Fernet key to store the password
    # encrypted; `DATASOURCES_LIVE_HOSTS` (comma-separated) limits which hosts may be contacted.
    datasources_live_enabled: bool = False
    datasources_secret_key: str = ""
    datasources_live_hosts: str = ""
    datasources_max_upload_bytes: int = Field(default=100 * 1024 * 1024, ge=1024)

    # run page -> Langfuse trace link (docs/observability.md); both set = `trace_url` on a run
    langfuse_base_url: str = Field(
        default="",
        description="Browser-reachable Langfuse origin, e.g. http://localhost:3000; empty = off",
    )
    langfuse_project_id: str = Field(
        default="",
        description="Langfuse project id used in trace links; empty = no trace link",
    )

    def trace_url(self, run_id: str) -> str | None:
        base = self.langfuse_base_url.strip().rstrip("/")
        project = self.langfuse_project_id.strip()
        if not (
            base and project and _HTTP_ORIGIN.fullmatch(base) and _PROJECT_ID.fullmatch(project)
        ):
            return None
        return f"{base}/project/{project}/traces/{trace_id_for_run(run_id)}"

    @property
    def csp_connect_src_list(self) -> list[str]:
        # only plain origins: a value must not be able to add directives (`;`) or quotes
        return [
            o for o in self.csp_connect_src.replace(",", " ").split() if _CSP_SOURCE.fullmatch(o)
        ]

    @property
    def datasources_live_host_list(self) -> list[str]:
        return [h.strip() for h in self.datasources_live_hosts.split(",") if h.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]
