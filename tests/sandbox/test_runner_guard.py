"""The runner's import guard decides by *who* asks: a library in site-packages may import
``ctypes`` while loading (numpy, scipy do), user code may not."""

from __future__ import annotations

import sys
import types

from dataworker.sandbox import _local_runner as runner

SITE = ["/venv/lib/python3.12/site-packages"]
STDLIB = "/usr/lib/python3.12"


def _namespace(filename: str, imported: bool) -> dict[str, object]:
    """Globals for code of ``filename``: those of an imported module (a real library's), or a
    plain dict (what code the user compiles gets)."""
    if not imported:
        return {}
    mod = types.ModuleType(f"fake_lib_{len(sys.modules)}")
    sys.modules[mod.__name__] = mod
    return mod.__dict__


def _frame_of(  # type: ignore[no-untyped-def]
    filename: str, outer: str | None = None, *, imported: bool = True
):
    """The frame of a function compiled from ``filename`` (called from ``outer``, if given)."""
    ns = _namespace(filename, imported)
    ns["grab"] = lambda: sys._getframe(1)
    exec(compile("def f():\n    return grab()\n", filename, "exec"), ns)
    if outer is None:
        return ns["f"]()  # type: ignore[operator]
    ons = _namespace(outer, imported)
    ons["f"] = ns["f"]
    exec(compile("def g():\n    return f()\n", outer, "exec"), ons)
    return ons["g"]()  # type: ignore[operator]


def _is_library(frame) -> bool:  # type: ignore[no-untyped-def]
    return runner.frame_is_library(frame, SITE, STDLIB)


def test_site_packages_frame_is_library() -> None:
    assert _is_library(_frame_of(f"{SITE[0]}/numpy/_core/_internal.py"))


def test_user_code_is_not_library() -> None:
    for name in ("<sandbox>", "<string>", "/work/x.py", "/opt/sandbox/runner.py"):
        assert not _is_library(_frame_of(name)), name


def test_stdlib_helper_called_by_user_is_user() -> None:
    assert not _is_library(_frame_of(f"{STDLIB}/pkgutil.py", outer="<sandbox>"))


def test_stdlib_helper_called_by_library_is_library() -> None:
    assert _is_library(_frame_of(f"{STDLIB}/ctypes/__init__.py", outer=f"{SITE[0]}/numpy/a.py"))


def test_frozen_importlib_is_transparent() -> None:
    assert not _is_library(_frame_of("<frozen importlib._bootstrap>", outer="<sandbox>"))
    assert _is_library(
        _frame_of("<frozen importlib._bootstrap>", outer=f"{SITE[0]}/scipy/stats/__init__.py")
    )


def test_user_callback_inside_a_library_is_still_user() -> None:
    assert not _is_library(_frame_of("<sandbox>", outer=f"{SITE[0]}/numpy/a.py"))


def test_user_code_labelled_as_a_library_file_is_user() -> None:
    """``compile(src, '<site-packages>/x.py')`` fakes the label, not the imported module."""
    assert not _is_library(_frame_of(f"{SITE[0]}/numpy/x.py", imported=False))
    assert not _is_library(
        _frame_of(f"{SITE[0]}/numpy/x.py", outer=f"{SITE[0]}/numpy/y.py", imported=False)
    )
