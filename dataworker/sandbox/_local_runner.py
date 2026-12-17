"""Child-side runner of ``LocalSubprocessSandbox``. Runs under ``python -I`` in a scrubbed process.

DEVELOPMENT ONLY. Everything here is best effort *inside the process it guards*: audit hooks,
patched library functions and rlimits stop honest mistakes and casual prompt-injected code, not
a determined attacker (who can use ctypes tricks, interpreter internals, native extensions, ...).
It is NOT an isolation boundary. See ``docs/sandbox.md``.

This file must stay standalone: it imports nothing from ``dataworker``.
"""

from __future__ import annotations

import json
import os
import re
import sys
import traceback

EXIT_POLICY = 87
SANDBOX_FILE = "<sandbox>"

DENY_IMPORTS = frozenset(
    {
        "ctypes",
        "_ctypes",
        "cffi",
        "subprocess",
        "_posixsubprocess",
        "multiprocessing",
        "pty",
        "webbrowser",
        "ftplib",
        "smtplib",
        "telnetlib",
        "xmlrpc",
        "ssl",
        "_ssl",
    }
)

# Events that are never allowed. Prefix match on the event name.
DENY_EVENTS = (
    "subprocess.",
    "os.system",
    "os.exec",
    "os.posix_spawn",
    "os.spawn",
    "os.forkpty",
    "os.startfile",
    "os.kill",
    "os.killpg",
    "os.chroot",
    "os.symlink",
    "os.link",
    "os.setxattr",
    "os.mkfifo",
    "os.mknod",
    "ctypes.",
    "pty.",
    "webbrowser.",
    "socket.connect",
    "socket.bind",
    "socket.sendto",
    "socket.sendmsg",
    "socket.getaddrinfo",
    "socket.gethostbyname",
    "socket.gethostbyaddr",
    "socket.getnameinfo",
    "socket.sethostname",
    "urllib.Request",
    "http.client.",
    "smtplib.",
    "ftplib.",
    "telnetlib.",
    "ssl.",
)

# event -> argument positions that are filesystem paths to be written / read.
WRITE_EVENTS = {
    "os.mkdir": (0,),
    "os.rmdir": (0,),
    "os.remove": (0,),
    "os.rename": (0, 1),
    "os.truncate": (0,),
    "os.chmod": (0,),
    "os.chown": (0,),
    "os.utime": (0,),
    "shutil.copyfile": (1,),
    "shutil.copymode": (1,),
    "shutil.copystat": (1,),
    "shutil.copytree": (1,),
    "shutil.move": (1,),
    "shutil.rmtree": (0,),
    "tempfile.mkdtemp": (0,),
    "tempfile.mkstemp": (0,),
}
READ_EVENTS = {
    "os.listdir": (0,),
    "os.scandir": (0,),
    "os.chdir": (0,),
    "glob.glob": (0,),
    "glob.glob/2": (0,),
    "shutil.copyfile": (0,),
    "shutil.copytree": (0,),
    "shutil.move": (0,),
}
READ_SPECIAL = ("/dev/null", "/dev/urandom", "/dev/random", "/dev/zero")
# Read-only system data some libraries need (time zones, locale).
READ_SYSTEM_PREFIXES = (
    "/usr/share/zoneinfo",
    "/usr/share/lib/zoneinfo",
    "/usr/share/locale",
    "/private/var/db/timezone",
    "/etc/localtime",
    "/etc/timezone",
    "/etc/mime.types",
    "/proc/self/",
    "/proc/cpuinfo",
    "/proc/meminfo",
    "/proc/sys/vm/",
    "/sys/devices/system/cpu",
    "/sys/fs/cgroup",
)
MAX_FORKS = 4


class SandboxViolation(PermissionError):
    """Raised inside the sandboxed code when it does something forbidden."""


def _real(path: object) -> str | None:
    if isinstance(path, int):  # a file descriptor: already open, already checked
        return None
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    if isinstance(path, os.PathLike):
        path = os.fspath(path)
        if isinstance(path, bytes):
            path = os.fsdecode(path)
    if not isinstance(path, str):
        return None
    return os.path.realpath(path)


def _show(path: object) -> str:
    return os.fsdecode(path) if isinstance(path, bytes | str) else str(path)


def _within(path: str, roots: list[str]) -> bool:
    return any(path == r or path.startswith(r + os.sep) for r in roots)


def main() -> None:
    root = sys.argv[1]
    meta = os.path.join(root, "meta")
    work = os.path.realpath(os.path.join(root, "work"))
    with open(os.path.join(meta, "config.json")) as fh:
        cfg = json.load(fh)
    with open(os.path.join(meta, "code.py"), encoding="utf-8") as fh:
        code = fh.read()

    import resource

    os.chdir(work)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    cpu = max(int(cfg["cpu_s"]), 1)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    nofile = int(cfg["max_open_files"])
    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(nofile, hard), min(nofile, hard)))
    fsize = int(cfg["max_file_bytes"])
    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))

    import polars as pl

    # No RLIMIT_AS: polars/jemalloc reserve address space and start background threads, and
    # an address-space cap makes them abort (seen on Linux CI). Memory is capped by the parent's
    # resident-memory watchdog instead.

    violations: list[str] = []
    state = {"forks": 0}

    import site
    import sysconfig

    read_roots = [work]
    for p in (sys.prefix, sys.exec_prefix, sys.base_prefix, sys.base_exec_prefix):
        read_roots.append(os.path.realpath(p))
    for p in sysconfig.get_paths().values():
        read_roots.append(os.path.realpath(p))
    for p in site.getsitepackages():
        read_roots.append(os.path.realpath(p))
    read_roots = sorted(set(read_roots))
    write_roots = [os.path.join(work, "outputs"), os.path.join(work, "scratch")]
    system_prefixes = [os.path.realpath(p) for p in READ_SYSTEM_PREFIXES]

    def violate(what: str) -> SandboxViolation:
        msg = f"{what} is not allowed in the sandbox"
        violations.append(msg)
        return SandboxViolation(msg)

    def can_read(path: str) -> bool:
        return _within(path, read_roots) or path in READ_SPECIAL or _within(path, system_prefixes)

    def can_write(path: str) -> bool:
        return _within(path, write_roots)

    def check_read(path: object, what: str) -> None:
        real = _real(path)
        if real is not None and not can_read(real):
            raise violate(f"{what} of '{_show(path)}'")

    def check_write(path: object, what: str) -> None:
        real = _real(path)
        if real is not None and not can_write(real):
            raise violate(f"{what} of '{_show(path)}'")

    write_flags = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC

    def hook(event: str, args: tuple) -> None:  # type: ignore[type-arg]
        try:
            if event == "open":
                path, mode, flags = args
                if path is None or isinstance(path, int):
                    return
                writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                    isinstance(flags, int) and bool(flags & write_flags)
                )
                (check_write if writing else check_read)(path, "opening")
            elif event == "import":
                top = str(args[0]).split(".")[0]
                if top in DENY_IMPORTS:
                    raise violate(f"importing '{top}'")
            elif event == "os.fork":
                state["forks"] += 1
                if state["forks"] > MAX_FORKS:
                    raise violate("forking more than a few times")
            elif event in WRITE_EVENTS or event in READ_EVENTS:
                for i in WRITE_EVENTS.get(event, ()):
                    if i < len(args):
                        check_write(args[i], event)
                for i in READ_EVENTS.get(event, ()):
                    if i < len(args) and args[i] is not None:
                        check_read(args[i], event)
            elif event.startswith(DENY_EVENTS):
                raise violate(f"'{event}'")
        except SandboxViolation:
            raise
        except Exception:  # a bug in the guard must not run the code unguarded
            raise violate(f"'{event}' (could not be checked)") from None

    # Drop denied modules that polars already imported so ``import x`` hits the import hook.
    for name in list(sys.modules):
        if name.split(".")[0] in DENY_IMPORTS:
            sys.modules.pop(name, None)

    _guard_polars(pl, can_read, can_write, violate)

    class Inputs:
        """Read-only mapping ``name -> polars DataFrame`` over the staged Parquet inputs."""

        def __init__(self, names: list[str]) -> None:
            self._names = sorted(names)
            self._cache: dict[str, object] = {}

        def __getitem__(self, name: str) -> object:
            if name not in self._names:
                raise KeyError(f"no input named {name!r}; available: {self._names}")
            if name not in self._cache:
                self._cache[name] = pl.read_parquet(os.path.join(work, "inputs", name + ".parquet"))
            return self._cache[name]

        def __contains__(self, name: object) -> bool:
            return name in self._names

        def __iter__(self):  # type: ignore[no-untyped-def]
            return iter(self._names)

        def __len__(self) -> int:
            return len(self._names)

        def keys(self) -> list[str]:
            return list(self._names)

        def __repr__(self) -> str:
            return f"inputs({self._names})"

    def _safe_name(name: str) -> str:
        bad = not isinstance(name, str) or not name or any(c in name for c in "/\\\0")
        if bad or name[0] == ".":
            raise ValueError(f"bad output name {name!r}")
        return name

    def save_table(name: str, df: object) -> str:
        """Write a polars DataFrame to ``outputs/<name>.parquet``."""
        path = os.path.join("outputs", _safe_name(name) + ".parquet")
        df.write_parquet(path)  # type: ignore[attr-defined]
        return path

    def save_json(name: str, obj: object) -> str:
        """Write JSON-serialisable ``obj`` to ``outputs/<name>.json``."""
        path = os.path.join("outputs", _safe_name(name) + ".json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, default=str)
        return path

    import linecache

    lines = code.splitlines(keepends=True)
    linecache.cache[SANDBOX_FILE] = (len(code), None, lines, SANDBOX_FILE)
    namespace = {
        "__name__": "__main__",
        "pl": pl,
        "inputs": Inputs(list(cfg["inputs"])),
        "OUTPUT_DIR": "outputs",
        "save_table": save_table,
        "save_json": save_json,
    }
    compiled = compile(code, SANDBOX_FILE, "exec")

    sys.addaudithook(hook)
    exit_code = 0
    try:
        exec(compiled, namespace)
    except SystemExit as exc:
        exit_code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    except BaseException as exc:
        tb = exc.__traceback__
        if tb is not None and tb.tb_next is not None:
            tb = tb.tb_next  # hide the runner's own frame
        traceback.print_exception(type(exc), exc, tb, file=sys.stderr)
        exit_code = 1
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    if violations:
        sys.stderr.write("dw-policy: " + "; ".join(dict.fromkeys(violations)) + "\n")
        sys.stderr.flush()
        os._exit(EXIT_POLICY)
    os._exit(exit_code)


def _guard_polars(pl, can_read, can_write, violate) -> None:  # type: ignore[no-untyped-def]
    """Polars reads and writes through native code, which the audit hook cannot see. Wrap the
    path-taking entry points. Best effort: native paths reachable some other way are not covered."""
    import functools

    denied = {
        "read_database",
        "read_database_uri",
        "read_delta",
        "scan_delta",
        "scan_iceberg",
        "read_excel",
        "read_ods",
    }
    denied_methods = {"write_database", "write_delta", "write_excel"}

    def paths_of(args, kwargs, skip):  # type: ignore[no-untyped-def]
        cands = list(args[skip : skip + 1])
        cands += [kwargs[k] for k in ("source", "file", "path") if k in kwargs]
        out: list[str] = []
        for c in cands:
            for item in c if isinstance(c, list | tuple) else [c]:
                if isinstance(item, os.PathLike):
                    item = os.fspath(item)
                if isinstance(item, str):
                    out.append(item)
        return out

    def wrap(fn, kind, label, skip=0):  # type: ignore[no-untyped-def]
        @functools.wraps(fn)
        def inner(*args, **kwargs):  # type: ignore[no-untyped-def]
            for p in paths_of(args, kwargs, skip):
                if "://" in p:
                    raise violate(f"{label} of the URL '{p}'")
                real = os.path.realpath(p)
                ok = can_write(real) if kind == "write" else can_read(real)
                if not ok:
                    raise violate(f"{label} of '{p}'")
            return fn(*args, **kwargs)

        return inner

    def refuse(label):  # type: ignore[no-untyped-def]
        def inner(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise violate(label)

        return inner

    guarded: set[int] = set()
    for name in dir(pl):
        if name in denied:
            setattr(pl, name, refuse(f"polars.{name}"))
        elif name.startswith(("read_", "scan_")) and callable(getattr(pl, name)):
            setattr(pl, name, wrap(getattr(pl, name), "read", f"polars.{name}"))
            guarded.add(id(getattr(pl, name)))
    # The same readers are reachable un-wrapped as ``polars.io.<fmt>.functions.<name>``.
    for mod_name, mod in list(sys.modules.items()):
        if not mod_name.startswith("polars.io") or mod is None:
            continue
        for name in dir(mod):
            fn = getattr(mod, name, None)
            if not name.startswith(("read_", "scan_")) or not callable(fn):
                continue
            if name in denied:
                setattr(mod, name, refuse(f"polars.{name}"))
            elif id(fn) not in guarded:
                setattr(mod, name, wrap(fn, "read", f"polars.{name}"))
                guarded.add(id(getattr(mod, name)))

    # Polars SQL has table functions (``read_csv('/path')``) that open paths and URLs natively.
    sql_reader = re.compile(r"\b(?:read|scan)_[a-z0-9_]*\s*\(", re.IGNORECASE)

    def guard_sql(fn, pos):  # type: ignore[no-untyped-def]
        @functools.wraps(fn)
        def inner(*args, **kwargs):  # type: ignore[no-untyped-def]
            query = kwargs.get("query", args[pos] if len(args) > pos else None)
            texts = query if isinstance(query, list | tuple) else [query]
            if any(not isinstance(t, str) or sql_reader.search(t) for t in texts):
                raise violate("a file or URL reader inside SQL")
            return fn(*args, **kwargs)

        return inner

    pl.sql = guard_sql(pl.sql, 0)
    for cls in (pl.DataFrame, pl.LazyFrame):
        cls.sql = guard_sql(cls.sql, 1)
    pl.SQLContext.execute = guard_sql(pl.SQLContext.execute, 1)  # type: ignore[method-assign]
    pl.sql_expr = guard_sql(pl.sql_expr, 0)
    for cls in (pl.DataFrame, pl.LazyFrame, pl.Expr):
        cls.deserialize = refuse(f"{cls.__name__}.deserialize")
    for cls in (pl.DataFrame, pl.LazyFrame):
        for name in dir(cls):
            if name in denied_methods:
                setattr(cls, name, refuse(f"{cls.__name__}.{name}"))
            elif name.startswith(("write_", "sink_")):
                setattr(cls, name, wrap(getattr(cls, name), "write", f"{cls.__name__}.{name}", 1))


if __name__ == "__main__":
    main()
