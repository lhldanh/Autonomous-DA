"""Serve the web run console at `/`, after every API route.

The console is the Vite + React app in `web/`; the API serves its build output, `web/dist`. The
build is not part of the Python package: run `npm --prefix web ci && npm --prefix web run build`
(the Docker images do it). If `web/dist` is absent the API still starts and serves the legacy
vanilla console (`dataworker/web/`) with a warning, until that console is removed.

`html=True` makes `/` answer with `index.html`. The app routes with `#/` fragments, so the server
never needs a history fallback: a directory without an index (for example `/assets/`) and any
unknown path are a 404 with the JSON error body, so nothing is listed. Only an explicit allowlist is
served (`is_public_asset`), which covers the hashed bundle names Vite writes under `/assets`.
"""

from __future__ import annotations

import logging
import mimetypes
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.types import Scope

log = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent.parent
# `web/` sits next to `dataworker/` in a checkout and in the Docker images (`/app/web/dist`).
DIST_DIR = PACKAGE_DIR.parent / "web" / "dist"
LEGACY_WEB_DIR = PACKAGE_DIR / "web"
WEB_DIR = DIST_DIR  # kept for callers that import the old name

# Do not depend on the host's mime tables (slim images have none): module scripts need a JS type.
for _ext, _type in {
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".html": "text/html",
}.items():
    mimetypes.add_type(_type, _ext)


# What the browser may fetch (SEC-09). Everything else that sits next to the build (source maps,
# dotfiles, package files) is never served.
# Extension point: add a name to `ROOT_FILES` or an extension to `ASSET_EXTENSIONS`.
ROOT_FILES = frozenset({"index.html"})
ASSET_DIR = "assets"
# Vite writes hashed `assets/index-<hash>.js` and `assets/style-<hash>.css`, plus anything copied
# from `web/public/assets`.
ASSET_EXTENSIONS = frozenset(
    {".js", ".css", ".svg", ".png", ".jpg", ".jpeg", ".webp", ".ico", ".woff", ".woff2", ".json", ".txt"}
)
_NEVER = frozenset({"package.json", "package-lock.json"})

# The legacy console (`dataworker/web/`): ES modules and app.css in the root.
_LEGACY_ROOT_FILES = frozenset({"index.html", "app.css"})
_LEGACY_ROOT_EXTENSIONS = frozenset({".js"})
_LEGACY_ASSET_EXTENSIONS = frozenset(
    {".svg", ".png", ".jpg", ".jpeg", ".webp", ".ico", ".woff", ".woff2", ".json", ".txt"}
)


def is_public_asset(path: str, *, legacy: bool = False) -> bool:
    """True if `path` (relative to the web root, as the mount sees it) may be served."""
    if path in ("", "."):
        return True  # `/` -> index.html
    if "\\" in path or "\x00" in path:
        return False
    parts = path.split("/")
    if any(p in ("", ".", "..") or p.startswith(".") for p in parts):
        return False
    name = parts[-1]
    ext = Path(name).suffix.lower()
    if name.lower() in _NEVER or name.endswith(".map") or ".test." in name:
        return False
    if len(parts) == 1:
        if legacy:
            return name in _LEGACY_ROOT_FILES or ext in _LEGACY_ROOT_EXTENSIONS
        return name in ROOT_FILES
    return parts[0] == ASSET_DIR and ext in (_LEGACY_ASSET_EXTENSIONS if legacy else ASSET_EXTENSIONS)


class AllowlistStaticFiles(StaticFiles):
    """`StaticFiles` that answers 404 for anything `is_public_asset` rejects."""

    def __init__(self, *args: object, legacy: bool = False, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self._legacy = legacy

    async def get_response(self, path: str, scope: Scope) -> Response:
        if scope["method"] in ("GET", "HEAD") and not is_public_asset(path, legacy=self._legacy):
            raise HTTPException(status_code=404)
        return await super().get_response(path, scope)


def mount_web(app: FastAPI, directory: Path | None = None) -> bool:
    """Mount the console at `/`. Call it last: a mount at `/` matches everything after it.

    `directory` defaults to the build (`$WEB_DIST_DIR`, else `web/dist`). Without a build it falls
    back to the legacy console with a warning. Returns False when there is nothing to serve.
    """
    dist = directory if directory is not None else Path(os.environ.get("WEB_DIST_DIR") or DIST_DIR)
    if (dist / "index.html").is_file():
        app.mount("/", AllowlistStaticFiles(directory=dist, html=True), name="web")
        return True
    if directory is None and (LEGACY_WEB_DIR / "index.html").is_file():
        log.warning(
            "web console is not built (%s): serving the legacy console. "
            "Run `npm --prefix web ci && npm --prefix web run build`.",
            dist,
        )
        app.mount(
            "/", AllowlistStaticFiles(directory=LEGACY_WEB_DIR, html=True, legacy=True), name="web"
        )
        return True
    if directory is None:
        log.warning(
            "web console is not built (%s): the API runs without it. "
            "Run `npm --prefix web ci && npm --prefix web run build`.",
            dist,
        )
    return False
