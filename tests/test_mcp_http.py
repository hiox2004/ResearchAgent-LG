"""Tests for the bearer-token gate in front of the MCP HTTP transport.

What: a tiny inner ASGI app stands in for MCP, so the gate is tested alone, plus one test that
puts the real FastMCP HTTP app behind it. Why: this is the only thing between a public URL and
the search service, so every rejection path must be pinned down. No network, no models.
"""

import pytest
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import PlainTextResponse
from starlette.testclient import TestClient

from research_agent.mcp_server.http import WeakTokenError, build_http_app, check_token_strength
from research_agent.mcp_server.server import create_server

TOKEN = "t" * 32


async def _inner(scope, receive, send):  # type: ignore[no-untyped-def]
    await PlainTextResponse("inner reached")(scope, receive, send)


def _client() -> TestClient:
    return TestClient(build_http_app(_inner, TOKEN))


def test_missing_token_is_rejected() -> None:
    r = _client().post("/mcp", json={})
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


def test_wrong_and_malformed_tokens_are_rejected() -> None:
    c = _client()
    assert c.post("/mcp", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert c.post("/mcp", headers={"Authorization": TOKEN}).status_code == 401  # no scheme
    assert c.post("/mcp", headers={"Authorization": f"Basic {TOKEN}"}).status_code == 401


def test_correct_token_reaches_inner_app() -> None:
    r = _client().post("/mcp", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 200
    assert r.text == "inner reached"


def test_health_is_open_and_leaks_nothing() -> None:
    r = _client().get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


@pytest.mark.parametrize("bad", [None, "", "short", "x" * 23])
def test_weak_token_refuses_to_start(bad: str | None) -> None:
    with pytest.raises(WeakTokenError):
        check_token_strength(bad)
    with pytest.raises(WeakTokenError):
        build_http_app(_inner, bad)


def test_real_mcp_app_is_gated() -> None:
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True, allowed_hosts=["testserver"]
    )
    mcp = create_server(transport_security=security)
    app = build_http_app(mcp.streamable_http_app(), TOKEN)
    with TestClient(app) as c:
        assert c.post("/mcp", json={}).status_code == 401
        authed = c.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={
                "Authorization": f"Bearer {TOKEN}",
                "Accept": "application/json, text/event-stream",
            },
        )
        # Past the gate: MCP itself answers (an error about the missing session is fine).
        assert authed.status_code != 401
