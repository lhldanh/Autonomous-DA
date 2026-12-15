"""Serve the static run console (`dataworker/web/`) at `/`, after every API route.

`html=True` makes `/` answer with `index.html`; a directory without an index (for example
`/assets/`) and any unknown path are a 404, so nothing is listed. Only an explicit allowlist of
web assets is served (`is_public_asset`). The folder ships inside the
package (hatch includes every file under `dataworker/`), so this also works when installed.
"""

from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.types import Scope

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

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


# What the browser may fetch (SEC-09). Everything else in `dataworker/web/` (package.json,
# contract.json, test/, source maps, dotfiles) ships with the package but is never served.
# Extension point: add a name to `ROOT_FILES` or an extension to `ASSET_EXTENSIONS`.
ROOT_FILES = frozenset({"index.html", "app.css"})
ROOT_EXTENSIONS = frozenset({".js"})  # the ES modules imported by app.js, mock.js, fixture.js
ASSET_DIR = "assets"
ASSET_EXTENSIONS = frozenset(
    {".svg", ".png", ".jpg", ".jpeg", ".webp", ".ico", ".woff", ".woff2", ".json", ".txt"}
)
_NEVER = frozenset({"package.json", "package-lock.json"})


def is_public_asset(path: str) -> bool:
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
        return name in ROOT_FILES or ext in ROOT_EXTENSIONS
    return parts[0] == ASSET_DIR and ext in ASSET_EXTENSIONS


class AllowlistStaticFiles(StaticFiles):
    """`StaticFiles` that answers 404 for anything `is_public_asset` rejects."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        if scope["method"] in ("GET", "HEAD") and not is_public_asset(path):
            raise HTTPException(status_code=404)
        return await super().get_response(path, scope)


def mount_web(app: FastAPI, directory: Path = WEB_DIR) -> bool:
    """Mount the console at `/`. Call it last: a mount at `/` matches everything after it."""
    if not (directory / "index.html").is_file():
        return False
    app.mount("/", AllowlistStaticFiles(directory=directory, html=True), name="web")
    return True
