"""HTTP transport for the MCP server, protected by a bearer token.

What: wraps FastMCP's streamable-HTTP ASGI app in a middleware that rejects any request that
does not carry `Authorization: Bearer <token>`. `/health` stays open so a tunnel or a load
balancer can check liveness without a secret.

Why: stdio (Phase 9) only works for clients that start the server on your own machine. A web
client such as claude.ai connects to a URL, which means the server is reachable by anyone who
learns that URL. A secret token is the minimum gate, and the server refuses to start without
one. The corpus is public papers, but unauthenticated callers could still burn your CPU.

How it fits: `scripts/serve_mcp.py --transport http` builds the app here and runs it with
uvicorn. The tools themselves are unchanged (mcp_server/server.py).

Limits (honest): a static bearer token is not OAuth. If a client's connector UI only supports
OAuth or no auth, this will not plug in as-is; that needs a real OAuth layer, not built here.
"""

from __future__ import annotations

import hmac

from starlette.types import ASGIApp, Receive, Scope, Send

MIN_TOKEN_CHARS = 24
OPEN_PATHS = frozenset({"/health"})


class WeakTokenError(ValueError):
    """Raised when the configured token is missing or too short to be a real secret."""


def check_token_strength(token: str | None) -> str:
    """Return the token, or raise. A guessable token is worse than none: it looks safe."""
    if not token or len(token) < MIN_TOKEN_CHARS:
        raise WeakTokenError(
            f"MCP_AUTH_TOKEN must be set and at least {MIN_TOKEN_CHARS} characters. "
            "Generate one with: uv run python scripts/serve_mcp.py --generate-token"
        )
    return token


class BearerTokenMiddleware:
    """Pure ASGI middleware: 401 unless the Authorization header carries the right token."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self._token = token.encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if scope["path"] in OPEN_PATHS:
            await _health(send)
            return
        supplied = b""
        for name, value in scope["headers"]:
            if name == b"authorization":
                prefix = b"Bearer "
                if value.startswith(prefix):
                    supplied = value[len(prefix) :]
                break
        # Concept: constant-time comparison. `==` stops at the first differing byte, so response
        # time can leak how much of a guess was right. compare_digest takes the same time.
        if not hmac.compare_digest(supplied, self._token):
            await _json(send, 401, b'{"error":"unauthorized"}', [(b"www-authenticate", b"Bearer")])
            return
        await self.app(scope, receive, send)


async def _json(
    send: Send, status: int, body: bytes, extra: list[tuple[bytes, bytes]] | None = None
) -> None:
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    await send(
        {"type": "http.response.start", "status": status, "headers": headers + (extra or [])}
    )
    await send({"type": "http.response.body", "body": body})


async def _health(send: Send) -> None:
    await _json(send, 200, b'{"status":"ok"}')


def build_http_app(mcp_app: ASGIApp, token: str | None) -> ASGIApp:
    """Wrap an MCP ASGI app with the token gate. Raises WeakTokenError for a bad token."""
    return BearerTokenMiddleware(mcp_app, check_token_strength(token))
