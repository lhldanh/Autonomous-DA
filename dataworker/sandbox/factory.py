"""The one place a sandbox backend is chosen (API and CLI share it).

``SANDBOX_BACKEND`` is ``none`` (default: no code execution, ``execute_python`` is not offered to
any agent) or ``docker`` (each call in a throwaway container of ``SANDBOX_IMAGE``).
"""

from __future__ import annotations

from dataworker.execution.artifacts import ArtifactStore
from dataworker.sandbox.base import Sandbox
from dataworker.sandbox.docker import DockerSandbox

DEFAULT_IMAGE = "dataworker-sandbox:latest"


def make_sandbox(backend: str, image: str, store: ArtifactStore) -> Sandbox | None:
    """``None`` unless ``backend`` is ``docker``; an unknown backend is an error."""
    name = backend.strip().lower()
    if name in ("", "none"):
        return None
    if name == "docker":
        return DockerSandbox(store, image=image.strip() or DEFAULT_IMAGE)
    raise ValueError(f"unknown SANDBOX_BACKEND {backend!r} (use 'none' or 'docker')")
