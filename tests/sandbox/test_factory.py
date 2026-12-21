from __future__ import annotations

from pathlib import Path

import pytest

from dataworker.execution import LocalArtifactStore
from dataworker.sandbox import make_sandbox
from dataworker.sandbox.docker import DockerSandbox
from dataworker.sandbox.factory import DEFAULT_IMAGE


def test_backend_names_and_image_blanks(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "a")
    assert make_sandbox(" None ", "x", store) is None
    assert make_sandbox("", "x", store) is None
    for blank in ("", "   "):
        box = make_sandbox("docker", blank, store)
        assert isinstance(box, DockerSandbox) and box.image == DEFAULT_IMAGE
    box = make_sandbox(" Docker ", " img:1 ", store)
    assert isinstance(box, DockerSandbox) and box.image == "img:1"
    with pytest.raises(ValueError, match="unknown SANDBOX_BACKEND"):
        make_sandbox("local", "x", store)
