"""Tests for the single-owner OAuth provider (mcp_server/oauth_provider.py).

The provider's async methods run under asyncio.run, so no pytest-asyncio plugin is needed.
Time is controlled by swapping the module's `time` for a fake clock.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import secrets
import sqlite3
import types
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from mcp.server.auth.provider import (
    AuthorizationParams,
    RefreshToken,
    RegistrationError,
    TokenError,
)
from mcp.shared.auth import OAuthClientInformationFull
from pydantic import AnyUrl

from research_agent.mcp_server import oauth_provider
from research_agent.mcp_server.oauth_provider import OwnerOAuthProvider

ISSUER = "https://owner.example.test"
REDIRECT = "http://localhost:53682/callback"
START_TIME = 1_800_000_000.0


class FakeClock:
    def __init__(self, start: float = START_TIME) -> None:
        self.now = start


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(oauth_provider, "time", types.SimpleNamespace(time=lambda: fake.now))
    return fake


def _provider(tmp_path: Path, static_token: str | None = None) -> OwnerOAuthProvider:
    return OwnerOAuthProvider(tmp_path / "oauth.sqlite", ISSUER, static_token=static_token)


def _client_info(
    redirect: str = REDIRECT, client_id: str | None = "client-1"
) -> OAuthClientInformationFull:
    return OAuthClientInformationFull(
        client_id=client_id,
        client_name="Claude",
        redirect_uris=[AnyUrl(redirect)],
        token_endpoint_auth_method="none",
        scope="mcp",
    )


def _pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode()).digest()
    return verifier, base64.urlsafe_b64encode(digest).decode().rstrip("=")


def _params(challenge: str, state: str | None = "xyz") -> AuthorizationParams:
    return AuthorizationParams(
        state=state,
        scopes=["mcp"],
        code_challenge=challenge,
        redirect_uri=AnyUrl(REDIRECT),
        redirect_uri_provided_explicitly=True,
    )


def _query(url: str, key: str) -> str:
    return parse_qs(urlparse(url).query)[key][0]


def _register(provider: OwnerOAuthProvider, client: OAuthClientInformationFull) -> None:
    asyncio.run(provider.register_client(client))


def _approve_flow(
    provider: OwnerOAuthProvider, client: OAuthClientInformationFull, challenge: str
) -> str:
    """Run authorize + owner approval and return the redirect URL carrying the code."""

    async def run() -> str:
        consent = await provider.authorize(client, _params(challenge))
        return await provider.approve(_query(consent, "req"))

    return asyncio.run(run())


def _code_from(redirect_url: str) -> str:
    return _query(redirect_url, "code")


def test_register_and_get_client(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    _register(provider, _client_info())

    loaded = asyncio.run(provider.get_client("client-1"))

    assert loaded is not None
    assert loaded.client_name == "Claude"
    assert [str(u) for u in loaded.redirect_uris or []] == [REDIRECT]
    assert asyncio.run(provider.get_client("no-such-client")) is None


def test_register_generates_client_id_when_missing(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info(client_id=None)

    _register(provider, client)

    assert client.client_id is None  # the caller's object is not mutated
    generated = _only_client_id(provider)
    assert len(generated) >= 16
    loaded = asyncio.run(provider.get_client(generated))
    assert loaded is not None
    assert loaded.client_id == generated


def _only_client_id(provider: OwnerOAuthProvider) -> str:
    conn = sqlite3.connect(provider.db_path)
    try:
        (client_id,) = conn.execute("SELECT client_id FROM clients").fetchone()
    finally:
        conn.close()
    return str(client_id)


@pytest.mark.parametrize(
    "redirect",
    ["http://example.com/cb", "http://10.0.0.5:8000/cb", "ftp://localhost/cb"],
)
def test_bad_redirect_scheme_or_host_is_rejected(tmp_path: Path, redirect: str) -> None:
    provider = _provider(tmp_path)

    with pytest.raises(RegistrationError) as info:
        _register(provider, _client_info(redirect=redirect))

    assert info.value.error == "invalid_redirect_uri"
    assert asyncio.run(provider.get_client("client-1")) is None


def test_https_and_loopback_redirects_are_accepted(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    _register(provider, _client_info(redirect="https://claude.example.test/cb", client_id="a"))
    _register(provider, _client_info(redirect="http://127.0.0.1:9000/cb", client_id="b"))

    assert asyncio.run(provider.get_client("a")) is not None
    assert asyncio.run(provider.get_client("b")) is not None


def test_authorize_returns_consent_url_and_pending_is_readable(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    _, challenge = _pkce()

    consent = asyncio.run(provider.authorize(client, _params(challenge)))

    assert consent.startswith(f"{ISSUER}/consent?req=")
    pending_id = _query(consent, "req")
    pending = provider.get_pending(pending_id)
    assert pending is not None
    assert pending.pending_id == pending_id
    assert pending.client_name == "Claude"
    assert pending.redirect_host == "localhost"
    assert pending.scopes == ["mcp"]
    assert provider.get_pending("not-a-real-id") is None


def test_approve_redirects_with_code_and_state_and_consumes_pending(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    _, challenge = _pkce()

    async def run() -> tuple[str, str]:
        consent = await provider.authorize(client, _params(challenge, state="s-123"))
        pending_id = _query(consent, "req")
        return pending_id, await provider.approve(pending_id)

    pending_id, redirect_url = asyncio.run(run())

    parsed = urlparse(redirect_url)
    assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == REDIRECT
    assert _query(redirect_url, "state") == "s-123"
    assert len(_code_from(redirect_url)) >= 40
    assert provider.get_pending(pending_id) is None
    with pytest.raises(KeyError):
        asyncio.run(provider.approve(pending_id))


def test_approve_keeps_existing_query_params_on_redirect(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info(redirect=REDIRECT + "?tenant=abc")
    _register(provider, client)
    _, challenge = _pkce()
    params = _params(challenge, state=None).model_copy(
        update={"redirect_uri": AnyUrl(REDIRECT + "?tenant=abc")}
    )

    async def run() -> str:
        consent = await provider.authorize(client, params)
        return await provider.approve(_query(consent, "req"))

    redirect_url = asyncio.run(run())

    assert _query(redirect_url, "tenant") == "abc"
    assert _query(redirect_url, "code")
    assert "state" not in parse_qs(urlparse(redirect_url).query)


def test_deny_returns_access_denied_and_consumes_pending(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    _, challenge = _pkce()

    async def run() -> tuple[str, str]:
        consent = await provider.authorize(client, _params(challenge, state="s-9"))
        pending_id = _query(consent, "req")
        return pending_id, await provider.deny(pending_id)

    pending_id, redirect_url = asyncio.run(run())

    assert _query(redirect_url, "error") == "access_denied"
    assert _query(redirect_url, "state") == "s-9"
    assert provider.get_pending(pending_id) is None


def test_code_exchange_succeeds_once_then_fails(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    _, challenge = _pkce()
    code = _code_from(_approve_flow(provider, client, challenge))

    async def run() -> tuple[str, str]:
        loaded = await provider.load_authorization_code(client, code)
        assert loaded is not None
        token = await provider.exchange_authorization_code(client, loaded)
        assert await provider.load_authorization_code(client, code) is None
        with pytest.raises(TokenError) as info:
            await provider.exchange_authorization_code(client, loaded)
        assert info.value.error == "invalid_grant"
        return token.access_token, token.refresh_token or ""

    access, refresh = asyncio.run(run())

    assert access and refresh and access != refresh
    assert asyncio.run(provider.load_access_token(access)) is not None


def test_token_response_shape(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    _, challenge = _pkce()
    code = _code_from(_approve_flow(provider, client, challenge))

    async def run():  # noqa: ANN202 - test helper
        loaded = await provider.load_authorization_code(client, code)
        assert loaded is not None
        return await provider.exchange_authorization_code(client, loaded)

    token = asyncio.run(run())

    assert token.token_type == "Bearer"
    assert token.expires_in == oauth_provider.ACCESS_TTL_SECONDS
    assert token.scope == "mcp"


def test_pkce_fields_round_trip_on_stored_code(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    _, challenge = _pkce()
    code = _code_from(_approve_flow(provider, client, challenge))

    loaded = asyncio.run(provider.load_authorization_code(client, code))

    assert loaded is not None
    assert loaded.code == code
    assert loaded.code_challenge == challenge
    assert str(loaded.redirect_uri) == REDIRECT
    assert loaded.redirect_uri_provided_explicitly is True
    assert loaded.client_id == "client-1"
    assert loaded.scopes == ["mcp"]
    assert loaded.subject == oauth_provider.OWNER_SUBJECT


def test_expired_code_is_rejected(tmp_path: Path, clock: FakeClock) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    _, challenge = _pkce()
    code = _code_from(_approve_flow(provider, client, challenge))

    clock.now += oauth_provider.CODE_TTL_SECONDS + 1

    assert asyncio.run(provider.load_authorization_code(client, code)) is None


def test_expired_pending_is_rejected(tmp_path: Path, clock: FakeClock) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    _, challenge = _pkce()
    consent = asyncio.run(provider.authorize(client, _params(challenge)))
    pending_id = _query(consent, "req")

    clock.now += oauth_provider.PENDING_TTL_SECONDS + 1

    assert provider.get_pending(pending_id) is None
    with pytest.raises(KeyError):
        asyncio.run(provider.approve(pending_id))


def test_expired_access_token_is_rejected(tmp_path: Path, clock: FakeClock) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    _, challenge = _pkce()
    code = _code_from(_approve_flow(provider, client, challenge))

    async def issue() -> str:
        loaded = await provider.load_authorization_code(client, code)
        assert loaded is not None
        token = await provider.exchange_authorization_code(client, loaded)
        return token.access_token

    access = asyncio.run(issue())
    assert asyncio.run(provider.load_access_token(access)) is not None

    clock.now += oauth_provider.ACCESS_TTL_SECONDS + 1

    assert asyncio.run(provider.load_access_token(access)) is None


def test_expired_refresh_token_is_rejected(tmp_path: Path, clock: FakeClock) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    _, challenge = _pkce()
    code = _code_from(_approve_flow(provider, client, challenge))

    async def issue() -> str:
        loaded = await provider.load_authorization_code(client, code)
        assert loaded is not None
        token = await provider.exchange_authorization_code(client, loaded)
        return token.refresh_token or ""

    refresh = asyncio.run(issue())
    clock.now += oauth_provider.REFRESH_TTL_SECONDS + 1

    assert asyncio.run(provider.load_refresh_token(client, refresh)) is None


def _issue_pair(
    provider: OwnerOAuthProvider, client: OAuthClientInformationFull
) -> tuple[str, str]:
    _, challenge = _pkce()
    code = _code_from(_approve_flow(provider, client, challenge))

    async def run() -> tuple[str, str]:
        loaded = await provider.load_authorization_code(client, code)
        assert loaded is not None
        token = await provider.exchange_authorization_code(client, loaded)
        return token.access_token, token.refresh_token or ""

    return asyncio.run(run())


def test_refresh_rotation_kills_old_refresh_and_access_tokens(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    old_access, old_refresh = _issue_pair(provider, client)

    async def rotate() -> tuple[str, str]:
        loaded = await provider.load_refresh_token(client, old_refresh)
        assert loaded is not None
        token = await provider.exchange_refresh_token(client, loaded, ["mcp"])
        return token.access_token, token.refresh_token or ""

    new_access, new_refresh = asyncio.run(rotate())

    assert new_refresh != old_refresh
    assert asyncio.run(provider.load_access_token(old_access)) is None
    assert asyncio.run(provider.load_access_token(new_access)) is not None
    assert asyncio.run(provider.load_refresh_token(client, new_refresh)) is not None
    # Replaying old_refresh is covered by the reuse tests below: it revokes the family.


def _rotate(
    provider: OwnerOAuthProvider, client: OAuthClientInformationFull, refresh: str
) -> tuple[str, str]:
    async def run() -> tuple[str, str]:
        loaded = await provider.load_refresh_token(client, refresh)
        assert loaded is not None
        token = await provider.exchange_refresh_token(client, loaded, ["mcp"])
        return token.access_token, token.refresh_token or ""

    return asyncio.run(run())


def test_reuse_of_rotated_refresh_token_revokes_whole_family(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    a0, r0 = _issue_pair(provider, client)
    a1, r1 = _rotate(provider, client, r0)
    a2, r2 = _rotate(provider, client, r1)  # the family now has three pairs; only r2 is live

    # A thief replays r0, an already-rotated token. The load call sees reuse and revokes.
    assert asyncio.run(provider.load_refresh_token(client, r0)) is None

    for access in (a0, a1, a2):
        assert asyncio.run(provider.load_access_token(access)) is None
    for refresh in (r0, r1, r2):
        assert asyncio.run(provider.load_refresh_token(client, refresh)) is None


def test_reuse_detected_at_exchange_revokes_family_and_raises(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    _, r0 = _issue_pair(provider, client)
    a1, r1 = _rotate(provider, client, r0)

    async def replay() -> None:
        # Build the token object as the SDK would after a successful load of the stale copy.
        stale = RefreshToken(
            token=r0, client_id="client-1", scopes=["mcp"], expires_at=int(START_TIME) + 99
        )
        with pytest.raises(TokenError) as info:
            await provider.exchange_refresh_token(client, stale, ["mcp"])
        assert info.value.error == "invalid_grant"

    asyncio.run(replay())

    # The raise must not roll back the revocation: the live token of the family is dead too.
    assert asyncio.run(provider.load_access_token(a1)) is None
    assert asyncio.run(provider.load_refresh_token(client, r1)) is None


def test_reuse_leaves_other_families_working(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    _, r0 = _issue_pair(provider, client)
    _rotate(provider, client, r0)
    other_access, other_refresh = _issue_pair(provider, client)  # a separate authorization

    assert asyncio.run(provider.load_refresh_token(client, r0)) is None  # reuse

    assert asyncio.run(provider.load_access_token(other_access)) is not None
    assert asyncio.run(provider.load_refresh_token(client, other_refresh)) is not None


def test_reuse_by_another_client_does_not_revoke_family(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    other = _client_info(client_id="client-2")
    _register(provider, client)
    _register(provider, other)
    _, r0 = _issue_pair(provider, client)
    a1, r1 = _rotate(provider, client, r0)

    # client-2 presents client-1's used token. It is refused, and client-1's family is intact.
    assert asyncio.run(provider.load_refresh_token(other, r0)) is None
    assert asyncio.run(provider.load_access_token(a1)) is not None
    assert asyncio.run(provider.load_refresh_token(client, r1)) is not None


def test_migration_adds_family_columns_to_existing_database(
    tmp_path: Path, clock: FakeClock
) -> None:
    # An old data/oauth.db: the token tables without family_id or used. Its one refresh token
    # is live and was never rotated.
    legacy = tmp_path / "oauth.sqlite"
    conn = sqlite3.connect(legacy)
    conn.executescript(
        """
        CREATE TABLE access_tokens (
            token_hash TEXT PRIMARY KEY, pair_id TEXT NOT NULL, client_id TEXT NOT NULL,
            data TEXT NOT NULL, expires_at REAL NOT NULL);
        CREATE TABLE refresh_tokens (
            token_hash TEXT PRIMARY KEY, pair_id TEXT NOT NULL, client_id TEXT NOT NULL,
            data TEXT NOT NULL, expires_at REAL NOT NULL);
        """
    )
    legacy_refresh = secrets.token_urlsafe(32)
    legacy_data = RefreshToken(
        token="unused", client_id="client-1", scopes=["mcp"], expires_at=int(START_TIME) + 3600
    ).model_dump_json(exclude={"token"})
    conn.execute(
        "INSERT INTO refresh_tokens (token_hash, pair_id, client_id, data, expires_at) "
        "VALUES (?, 'old-pair', 'client-1', ?, ?)",
        (hashlib.sha256(legacy_refresh.encode()).hexdigest(), legacy_data, START_TIME + 3600),
    )
    conn.commit()
    conn.close()

    provider = _provider(tmp_path)  # runs the migration
    _provider(tmp_path)  # running it again changes nothing and must not fail
    client = _client_info()

    conn = sqlite3.connect(legacy)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(refresh_tokens)")}
    family = conn.execute("SELECT family_id, used FROM refresh_tokens").fetchone()
    conn.close()
    assert {"family_id", "used"} <= columns
    assert family == ("old-pair", 0)  # the legacy pair becomes its own family

    # The legacy token still works, and its rotation joins the family, so a replay revokes it.
    loaded = asyncio.run(provider.load_refresh_token(client, legacy_refresh))
    assert loaded is not None
    new_access, new_refresh = _rotate(provider, client, legacy_refresh)
    assert asyncio.run(provider.load_refresh_token(client, legacy_refresh)) is None
    assert asyncio.run(provider.load_access_token(new_access)) is None
    assert asyncio.run(provider.load_refresh_token(client, new_refresh)) is None


def test_refresh_exchange_rejects_scope_not_granted(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    _, refresh = _issue_pair(provider, client)

    async def run() -> None:
        loaded = await provider.load_refresh_token(client, refresh)
        assert loaded is not None
        with pytest.raises(TokenError) as info:
            await provider.exchange_refresh_token(client, loaded, ["mcp", "admin"])
        assert info.value.error == "invalid_scope"

    asyncio.run(run())


def test_revoke_access_token_removes_its_refresh_token(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    access, refresh = _issue_pair(provider, client)

    async def run() -> None:
        loaded = await provider.load_access_token(access)
        assert loaded is not None
        await provider.revoke_token(loaded)
        assert await provider.load_access_token(access) is None
        assert await provider.load_refresh_token(client, refresh) is None
        # revoking something unknown or already revoked does nothing and does not raise
        await provider.revoke_token(loaded)

    asyncio.run(run())


def test_revoke_refresh_token_removes_its_access_token(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    access, refresh = _issue_pair(provider, client)

    async def run() -> None:
        loaded = await provider.load_refresh_token(client, refresh)
        assert loaded is not None
        await provider.revoke_token(loaded)
        assert await provider.load_access_token(access) is None
        assert await provider.load_refresh_token(client, refresh) is None

    asyncio.run(run())


def test_static_token_is_accepted_and_wrong_token_rejected(tmp_path: Path) -> None:
    static = secrets.token_urlsafe(40)
    provider = _provider(tmp_path, static_token=static)

    accepted = asyncio.run(provider.load_access_token(static))
    rejected = asyncio.run(provider.load_access_token(static + "x"))
    also_rejected = asyncio.run(provider.load_access_token("wrong"))

    assert accepted is not None
    assert accepted.client_id == "static-token"
    assert accepted.scopes == ["mcp"]
    assert accepted.expires_at is not None and accepted.expires_at > START_TIME + 10 * 365 * 86400
    assert rejected is None
    assert also_rejected is None


def test_no_static_token_configured_rejects_any_bearer(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    assert asyncio.run(provider.load_access_token(secrets.token_urlsafe(40))) is None


def test_database_contains_no_plaintext_secrets(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    client = _client_info()
    _register(provider, client)
    _, challenge = _pkce()

    async def consent() -> str:
        return await provider.authorize(client, _params(challenge))

    consent_url = asyncio.run(consent())
    pending_id = _query(consent_url, "req")
    redirect_url = asyncio.run(provider.approve(pending_id))
    code = _code_from(redirect_url)

    async def exchange() -> tuple[str, str]:
        loaded = await provider.load_authorization_code(client, code)
        assert loaded is not None
        token = await provider.exchange_authorization_code(client, loaded)
        return token.access_token, token.refresh_token or ""

    access, refresh = asyncio.run(exchange())

    secrets_issued = [pending_id, code, access, refresh]
    db_bytes = b"".join(p.read_bytes() for p in provider.db_path.parent.glob("oauth.sqlite*"))
    for secret in secrets_issued:
        assert secret.encode() not in db_bytes
    # the hashes are what is stored, so a lookup by hash must find the row
    assert hashlib.sha256(access.encode()).hexdigest().encode() in db_bytes
