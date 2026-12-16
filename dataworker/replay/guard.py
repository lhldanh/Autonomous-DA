"""Small ASGI middlewares for the public replay server: request size cap and response headers.

Pure ASGI (no framework imports) so they also run under the test client and uvicorn unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, MutableMapping, Sequence
from typing import Any

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "cross-origin",  # the UI may be on another origin (CORS)
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}

# Content-Security-Policy of the static console (SEC-08). No inline script or style attribute and
# no `eval`: scripts are same-origin modules, styles come from app.css (the code only sets
# properties through the CSSOM, which CSP allows). The only third party is Google Fonts.
# `connect_src` extends `connect-src` for a console that talks to another API origin (`?api=`).
_FONT_STYLES = "https://fonts.googleapis.com"
_FONT_FILES = "https://fonts.gstatic.com"


def console_csp(connect_src: Sequence[str] = ()) -> str:
    connect = " ".join(["'self'", *connect_src])
    return "; ".join(
        [
            "default-src 'self'",
            "script-src 'self'",
            f"style-src 'self' {_FONT_STYLES}",
            f"font-src 'self' {_FONT_FILES}",
            "img-src 'self' data:",
            f"connect-src {connect}",
            "object-src 'none'",
            "base-uri 'none'",
            "form-action 'self'",
            "frame-ancestors 'none'",
        ]
    )


# The interactive API docs load their assets from a CDN and run an inline bootstrap script.
CSP_EXEMPT_PREFIXES = ("/docs", "/redoc")


async def _send_413(send: Send, limit: int) -> None:
    body = json.dumps(
        {"error": {"code": "payload_too_large", "message": f"request body over {limit} bytes"}}
    ).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"connection", b"close"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class BodyLimitMiddleware:
    """Rejects bodies over `max_bytes` with 413: by `Content-Length` up front, and by counting
    streamed bytes (chunked uploads have no length)."""

    def __init__(
        self, app: ASGIApp, max_bytes: int, path_limits: dict[str, int] | None = None
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.path_limits = path_limits or {}  # exact request path -> its own cap

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        max_bytes = self.path_limits.get(scope.get("path", ""), self.max_bytes)
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                too_big = int(declared) > max_bytes
            except ValueError:
                too_big = True
            if too_big:
                await _send_413(send, max_bytes)
                return
        seen = 0
        started = rejected = False

        async def counting_receive() -> Message:
            nonlocal seen, rejected
            message = await receive()
            if message["type"] == "http.request" and not rejected:
                seen += len(message.get("body", b""))
                if seen > max_bytes:
                    # The app must not see (or choke on) a half body: answer now, then
                    # present a disconnected client to whatever is reading it.
                    rejected = True
                    if not started:
                        await _send_413(send, max_bytes)
                    return {"type": "http.disconnect"}
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if rejected:
                return  # the 413 is already out
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        await self.app(scope, counting_receive, tracking_send)


class SecurityHeadersMiddleware:
    """Adds fixed hardening headers; JSON/API responses without a cache policy get `no-store`."""

    def __init__(
        self,
        app: ASGIApp,
        headers: dict[str, str] | None = None,
        csp: str | None = None,
    ) -> None:
        self.app = app
        self._headers = [
            (k.lower().encode(), v.encode()) for k, v in (headers or SECURITY_HEADERS).items()
        ]
        self._csp = csp.encode() if csp else None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        exempt = scope.get("path", "").startswith(CSP_EXEMPT_PREFIXES)

        async def wrapped(message: Message) -> None:
            if message["type"] == "http.response.start":
                present = {k.lower() for k, _ in message.get("headers", [])}
                extra = [(k, v) for k, v in self._headers if k not in present]
                if (
                    self._csp is not None
                    and not exempt
                    and b"content-security-policy" not in present
                ):
                    extra.append((b"content-security-policy", self._csp))
                if b"cache-control" not in present:
                    extra.append((b"cache-control", b"no-store"))
                message = {**message, "headers": [*message.get("headers", []), *extra]}
            await send(message)

        await self.app(scope, receive, wrapped)
