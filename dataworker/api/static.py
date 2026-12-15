"""Serve the static run console (`dataworker/web/`) at `/`, after every API route.

`html=True` makes `/` answer with `index.html`; a directory without an index (for example
`/assets/`) and any unknown path are a 404, so nothing is listed. The folder ships inside the
package (hatch includes every file under `dataworker/`), so this also works when installed.
"""

from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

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


def mount_web(app: FastAPI, directory: Path = WEB_DIR) -> bool:
    """Mount the console at `/`. Call it last: a mount at `/` matches everything after it."""
    if not (directory / "index.html").is_file():
        return False
    app.mount("/", StaticFiles(directory=directory, html=True), name="web")
    return True
