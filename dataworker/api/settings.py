"""API settings, read from the environment (``DEMO_REPLAY_ONLY``, ``CORS_ORIGINS``, ...)."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ApiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    demo_replay_only: bool = False  # public demo: POST /runs, cancel, answer, resume return 403
    cors_origins: str = ""  # comma-separated origins; empty = CORS disabled
    max_objective_chars: int = Field(default=2000, ge=1, le=10_000)
    rate_limit_per_minute: int = Field(default=10, ge=1)  # POST /runs, per client IP
    trust_forwarded_for: bool = False  # honour X-Forwarded-For (only behind a trusted proxy)
    sse_heartbeat_s: float = Field(default=15.0, gt=0)
    sse_poll_s: float = Field(default=0.5, gt=0)
    sse_max_s: float = Field(default=3600.0, gt=0)  # a stream is closed after this long
    artifact_preview_rows: int = Field(default=20, ge=1)
    artifact_preview_max_rows: int = Field(default=100, ge=1)
    artifacts_dir: Path = Path(".dataworker/artifacts")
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

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]
