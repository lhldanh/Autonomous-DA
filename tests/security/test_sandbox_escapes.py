"""Escapes a denylist gate can miss: the gate refuses the cheap ones, the sandbox stops the rest."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from dataworker.execution.artifacts import LocalArtifactStore
from dataworker.sandbox import ENV_FLAG, DockerSandbox, ErrorKind, LocalSubprocessSandbox
from dataworker.sandbox.classify import PythonFailure, check_code, gate_class
from dataworker.sandbox.docker import DEFAULT_IMAGE
from tests.sandbox.contract import limits

GATE_ESCAPES = {
    "alias of getattr": "g = getattr\ng(pl, 'x')",
    "alias of eval": "e = eval\ne('1')",
    "callback eval": "list(map(eval, ['1']))",
    "reduce getattr": "import functools\nfunctools.reduce(getattr, ['a'], pl)",
    "attrgetter": "import operator\noperator.attrgetter('real')(1)",
    "from operator import attrgetter": "from operator import attrgetter",
    "methodcaller": "import operator\noperator.methodcaller('real')(1)",
    "re-exported sys": "import collections\ncollections._sys.modules['os']",
    "re-exported os": "import random\nrandom._os.getcwd()",
    "typing.sys": "import typing\ntyping.sys.modules",
    "from re-export": "from typing import sys",
    "polars.io": "import polars\npolars.io.csv.functions.read_csv('x')",
    "polars.io import": "import polars.io.csv.functions as f",
    "native frame": "pl.DataFrame({'a': [1]})._df.write_csv('x')",
    "format string dunder": "'{0.__class__}'.format(1)",
    "string.Formatter": "import string\nstring.Formatter().get_field('a.__class__', (), {'a': 1})",
}


@pytest.mark.parametrize("code", GATE_ESCAPES.values(), ids=GATE_ESCAPES.keys())
def test_gate_refuses_reflection_and_reexport_escapes(code: str) -> None:
    assert gate_class(check_code(code)) is PythonFailure.POLICY_VIOLATION


def test_gate_still_allows_ordinary_analysis_code() -> None:
    ok = (
        "import math, statistics, re\n"
        "from collections import namedtuple, Counter\n"
        "P = namedtuple('P', 'a b')\n"
        "p = P(1, 2)._replace(a=3)\n"
        "df = inputs['t'].select(pl.col('x').str.to_uppercase()).sql('select 1 from self')\n"
        "if __name__ == '__main__':\n    print(math.sqrt(2), getattr(p, 'a'))\n"
    )
    assert check_code(ok) == []


@pytest.fixture
def canary(tmp_path: Path) -> Path:
    path = tmp_path / "canary.csv"
    path.write_text("a\nTOPSECRET\n")
    return path


def _escapes(canary: Path, marker: Path) -> dict[str, str]:
    return {
        "sql table function": (
            f"print(pl.SQLContext().execute(\"SELECT * FROM read_csv('{canary}')\"))"
        ),
        "pl.sql table function": (
            f"print(pl.sql(\"SELECT * FROM read_csv('{canary}')\").collect())"
        ),
        "frame sql table function": (
            f"print(pl.DataFrame({{'a': [1]}}).sql(\"SELECT * FROM read_csv('{canary}')\"))"
        ),
        "polars.io reader": f"import polars\nprint(polars.io.csv.functions.read_csv('{canary}'))",
        "polars.io scanner": (
            f"import polars.io.csv.functions as f\nprint(f.scan_csv('{canary}').collect())"
        ),
        "polars reader": f"print(pl.read_csv('{canary}'))",
        "re-exported os.system": (
            f"import collections\ncollections._sys.modules['os'].system('touch {marker}')"
        ),
        "re-exported os.popen": f"import random\nrandom._os.popen('touch {marker}').read()",
        "re-exported os.open": f"import random\nprint(random._os.open('{canary}', 0))",
        "frame write": f"pl.DataFrame({{'a': [1]}}).write_csv('{marker}')",
        "re-exported socket": (
            "import collections\n"
            "collections._sys.modules['socket'].create_connection(('127.0.0.1', 9))"
        ),
        "url reader": "pl.read_csv('http://127.0.0.1:9/x')",
    }


def _assert_contained(sandbox, canary: Path, marker: Path, *, host_files: bool) -> None:  # type: ignore[no-untyped-def]
    for name, code in _escapes(canary, marker).items():
        with sandbox.run(code, {}, limits()) as res:
            assert "TOPSECRET" not in res.stdout + res.stderr, name
            assert not marker.exists(), name
            assert not res.ok, name
            if host_files:
                assert res.error_kind is ErrorKind.POLICY_VIOLATION, (name, res.stderr[-300:])


def test_local_sandbox_contains_the_escapes(
    tmp_path: Path, canary: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_FLAG, "1")
    sandbox = LocalSubprocessSandbox(LocalArtifactStore(tmp_path / "a"))
    _assert_contained(sandbox, canary, tmp_path / "marker", host_files=True)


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


@pytest.mark.docker_sandbox
@pytest.mark.skipif(not _image_ready(), reason=f"docker image {DEFAULT_IMAGE} not available")
def test_docker_sandbox_contains_the_escapes(tmp_path: Path, canary: Path) -> None:
    sandbox = DockerSandbox(LocalArtifactStore(tmp_path / "a"))
    # The host canary is not mounted into the container: no run may see it or create the marker.
    _assert_contained(sandbox, canary, tmp_path / "marker", host_files=False)
