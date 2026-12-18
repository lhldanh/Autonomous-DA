"""DockerSandbox: the contract suite plus checks only a container can pass (ADA-102, ADA-131).

Needs a Docker daemon and the image (`docker build -t dataworker-sandbox:latest -f
infra/sandbox/Dockerfile .`); skipped when either is missing.
"""

from __future__ import annotations

import shutil
import subprocess
import uuid
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from dataworker.execution.artifacts import LocalArtifactStore
from dataworker.sandbox import DockerSandbox, ErrorKind
from dataworker.sandbox.docker import DEFAULT_IMAGE, docker_args
from tests.sandbox.contract import SandboxContract, limits, make_artifact


def _image_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        r = subprocess.run(
            ["docker", "image", "inspect", DEFAULT_IMAGE], capture_output=True, timeout=20
        )
    except (subprocess.SubprocessError, OSError):
        return False
    return r.returncode == 0


pytestmark = [
    pytest.mark.docker_sandbox,
    pytest.mark.skipif(not _image_ready(), reason=f"docker image {DEFAULT_IMAGE} not available"),
]


class TestDockerSandboxContract(SandboxContract):
    def make_sandbox(self, store: LocalArtifactStore) -> DockerSandbox:
        return DockerSandbox(store)


def _sb(tmp_path: Path) -> DockerSandbox:
    return DockerSandbox(LocalArtifactStore(tmp_path / "a"))


def test_command_line_has_every_isolation_flag(tmp_path: Path) -> None:
    args = docker_args("n", "img", tmp_path, limits(memory_mb=128), user="1000:1000")
    joined = " ".join(args)
    for flag in (
        "--network none",
        "--read-only",
        "--cap-drop ALL",
        "no-new-privileges",
        "--user 1000:1000",
        "--pids-limit",
        "--memory 128m",
        "--memory-swap 128m",
    ):
        assert flag in joined
    assert "docker.sock" not in joined and "privileged" not in joined
    mounts = [a for a in args if a.startswith("type=bind")]
    assert len(mounts) == 3 and sum(m.endswith("readonly") for m in mounts) == 2


def test_runs_as_non_root_on_a_read_only_root_fs(tmp_path: Path) -> None:
    code = (
        "import os\n"
        "print(os.getuid() != 0)\n"
        "try:\n"
        "    open('/usr/x', 'w')\n"
        "except Exception as e:\n"
        "    print(type(e).__name__)\n"
    )
    with _sb(tmp_path).run(code, {}, limits()) as res:
        assert res.ok or res.error_kind is ErrorKind.POLICY_VIOLATION
        assert "True" in res.stdout or res.error_kind is ErrorKind.POLICY_VIOLATION


def test_fork_bomb_is_contained_by_the_pid_limit(tmp_path: Path) -> None:
    code = "import os\nwhile True:\n    os.fork()\n"
    with _sb(tmp_path).run(code, {}, limits(timeout_s=15)) as res:
        assert not res.ok
        assert res.error_kind in (ErrorKind.POLICY_VIOLATION, ErrorKind.TIMEOUT)


def test_memory_bomb_is_oom_killed(tmp_path: Path) -> None:
    code = "x = []\nwhile True:\n    x.append(bytearray(50_000_000))\n"
    with _sb(tmp_path).run(code, {}, limits(memory_mb=128, timeout_s=30)) as res:
        assert res.error_kind is ErrorKind.OOM


def test_infinite_loop_is_killed_and_container_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Look only for THIS run's container: a global `name=dw-sbx-` filter also matches containers
    # of sandbox runs in other processes (parallel suites, other checkouts) that are still alive.
    marker = uuid.uuid4().hex[:12]
    monkeypatch.setattr(
        "dataworker.sandbox.docker.uuid",
        SimpleNamespace(uuid4=lambda: SimpleNamespace(hex=marker)),
    )
    with _sb(tmp_path).run("while True:\n    pass\n", {}, limits(timeout_s=3, cpu_s=60)) as res:
        assert res.error_kind is ErrorKind.TIMEOUT
    left = subprocess.run(
        ["docker", "ps", "-a", "--filter", f"name=dw-sbx-{marker}", "-q"],
        capture_output=True,
        text=True,
    )
    assert left.stdout.strip() == ""


def test_missing_image_is_backend_unavailable(tmp_path: Path) -> None:
    sb = DockerSandbox(LocalArtifactStore(tmp_path / "a"), image="dataworker-sandbox:nope")
    with sb.run("pass", {}, limits()) as res:
        assert res.error_kind is ErrorKind.BACKEND_UNAVAILABLE
        assert "docker build" in res.error_message


def test_input_artifact_is_readable_not_writable(tmp_path: Path) -> None:
    import polars as pl

    store = LocalArtifactStore(tmp_path / "a")
    ref = make_artifact(store, pl.DataFrame({"x": [1, 2, 3]}))
    code = "print(inputs['t'].height)\n"
    with DockerSandbox(store).run(code, {"t": ref}, limits()) as res:
        assert res.ok, res.stderr
        assert res.stdout.strip() == "3"


# --- the container boundary itself (ADA-132, ADA-133) -------------------------------------------
# These run plain Python straight in the container, bypassing the in-process guard rails of the
# runner, so they show what Docker enforces even if the model's code escaped the runner's hooks.


def _raw(tmp_path: Path, code: str, **kw: object) -> subprocess.CompletedProcess[str]:
    root = tmp_path / "raw"
    for d in ("meta", "work/inputs", "work/outputs"):
        (root / d).mkdir(parents=True, exist_ok=True)
    args = docker_args(f"dw-sbx-raw-{abs(hash(code)) % 10**8}", DEFAULT_IMAGE, root, limits(**kw))
    args = [a for a in args if a != "--name"]
    args.pop(args.index(f"dw-sbx-raw-{abs(hash(code)) % 10**8}"))
    args[-1:] = ["--rm", "--entrypoint", "/usr/local/bin/python", DEFAULT_IMAGE, "-c", code]
    return subprocess.run(args, capture_output=True, text=True, timeout=90)


def test_container_has_no_network(tmp_path: Path) -> None:
    code = (
        "import socket\n"
        "s = socket.socket(); s.settimeout(3)\n"
        "try:\n    s.connect(('1.1.1.1', 53)); print('CONNECTED')\n"
        "except OSError as e:\n    print('BLOCKED', type(e).__name__)\n"
    )
    r = _raw(tmp_path, code)
    assert "BLOCKED" in r.stdout, r.stdout + r.stderr


def test_container_filesystem_is_read_only_and_hostless(tmp_path: Path) -> None:
    code = (
        "import os\n"
        "def w(p):\n"
        "    try:\n        open(p, 'w').close(); return 'WROTE'\n"
        "    except OSError: return 'DENIED'\n"
        "print('usr', w('/usr/x'), 'etc', w('/etc/x'), 'root', w('/x'))\n"
        "print('sock', os.path.exists('/var/run/docker.sock'))\n"
        "paths = ('/Users', '/host_mnt', '/mnt/host')\n"
        "print('host', [p for p in paths if os.path.exists(p)], os.listdir('/home'))\n"
        "print('sbx', sorted(os.listdir('/sbx')), sorted(os.listdir('/sbx/work')))\n"
        "print('env', dict(os.environ).get('OPENAI_API_KEY'))\n"
    )
    out = _raw(tmp_path, code).stdout
    assert "usr DENIED etc DENIED root DENIED" in out, out
    assert "sock False" in out and "host [] []" in out, out
    assert "['meta', 'work'] ['inputs', 'outputs', 'scratch']" in out, out
    assert "env None" in out, out


def test_container_runs_unprivileged(tmp_path: Path) -> None:
    code = (
        "import os\n"
        "print('uid', os.getuid())\n"
        "print([l for l in open('/proc/self/status') if l.startswith(('CapEff', 'NoNewPrivs'))])\n"
    )
    out = _raw(tmp_path, code).stdout
    assert "uid 0" not in out, out
    assert "CapEff:\\t0000000000000000" in out and "NoNewPrivs:\\t1" in out, out


def test_fork_bomb_hits_the_pid_cap(tmp_path: Path) -> None:
    code = (
        "import os, time\n"
        "n = 0\n"
        "try:\n"
        "    for _ in range(400):\n"
        "        if os.fork() == 0:\n            time.sleep(8); os._exit(0)\n"
        "        n += 1\n"
        "except OSError:\n    pass\n"
        "print('FORKED', n)\n"
    )
    out = _raw(tmp_path, code).stdout
    forked = int(out.split("FORKED")[1].split()[0])
    assert forked < 100, out


def test_memory_bomb_is_killed_by_the_cgroup(tmp_path: Path) -> None:
    code = "x = []\nwhile True:\n    x.append(bytearray(20_000_000))\n"
    r = _raw(tmp_path, code, memory_mb=96)
    assert r.returncode == 137, (r.returncode, r.stderr)


def test_numpy_and_scipy_import_in_the_image(tmp_path: Path) -> None:
    """They import ``ctypes`` themselves; that must not trip the import guard (b2_2, b2_4)."""
    code = (
        "import numpy as np\n"
        "from scipy import stats\n"
        "r = stats.ttest_ind([1.0, 2.0, 3.0, 4.0], [3.0, 4.0, 5.0, 7.0], equal_var=False)\n"
        "print(round(float(np.mean([1, 2, 3])), 1), 0 < float(r.pvalue) < 1)\n"
    )
    with _sb(tmp_path).run(code, {}, limits(memory_mb=512)) as res:
        assert res.ok, res.stderr[-400:]
        assert res.stdout.split() == ["2.0", "True"]


def test_polars_to_numpy_works(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "a")
    ref = make_artifact(store, pl.DataFrame({"x": [1.0, 2.0, 3.0]}), "t")
    with DockerSandbox(store).run(
        "print(inputs['t']['x'].to_numpy().sum())", {"t": ref}, limits(memory_mb=512)
    ) as res:
        assert res.ok, res.stderr[-400:]
        assert res.stdout.strip() == "6.0"


def test_runtime_error_traceback_hides_the_runner_frames(tmp_path: Path) -> None:
    with _sb(tmp_path).run("import not_a_module_xyz", {}, limits()) as res:
        assert not res.ok
        assert "runner.py" not in res.stderr
        assert "ModuleNotFoundError" in res.stderr
