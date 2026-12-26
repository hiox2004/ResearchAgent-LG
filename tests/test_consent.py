"""Tests for the OAuth consent page: passphrase hashing, the page, CSRF, lockout, and headers.

What: a fake in-memory provider stands in for the real OAuth provider, and a fake clock drives
the lockout window. Why: the consent page is the only human checkpoint before a client gets
access to the corpus, so each refusal path (bad passphrase, bad CSRF, lockout, XSS) is pinned.
No network, no real OAuth.
"""

import re
from dataclasses import dataclass, field

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from research_agent.mcp_server.consent import (
    SECURITY_HEADERS,
    hash_passphrase,
    make_consent_routes,
    verify_passphrase,
)

PASSPHRASE = "correct horse battery staple"
WRONG = "wrong passphrase!!"
REDIRECT = "https://client.example/callback?code=abc"
PENDING = "req-123"


@dataclass
class FakePending:
    pending_id: str
    client_name: str
    redirect_host: str
    scopes: list[str] = field(default_factory=list)


class FakeProvider:
    """In-memory stand-in for the OAuth provider. Records every approve/deny call."""

    def __init__(self) -> None:
        self.pending: dict[str, FakePending] = {}
        self.approved: list[str] = []
        self.denied: list[str] = []

    def add(self, info: FakePending) -> None:
        self.pending[info.pending_id] = info

    def get_pending(self, pending_id: str) -> FakePending | None:
        return self.pending.get(pending_id)

    async def approve(self, pending_id: str) -> str:
        if pending_id not in self.pending:
            raise KeyError(pending_id)
        del self.pending[pending_id]
        self.approved.append(pending_id)
        return REDIRECT

    async def deny(self, pending_id: str) -> str:
        if pending_id not in self.pending:
            raise KeyError(pending_id)
        del self.pending[pending_id]
        self.denied.append(pending_id)
        return "https://client.example/callback?error=access_denied"


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture(scope="module")
def pass_hash() -> str:
    return hash_passphrase(PASSPHRASE)


@pytest.fixture
def provider() -> FakeProvider:
    p = FakeProvider()
    p.add(
        FakePending(
            pending_id=PENDING,
            client_name="Example Client",
            redirect_host="client.example",
            scopes=["corpus:search"],
        )
    )
    return p


def _client(
    provider: FakeProvider,
    pass_hash: str,
    clock: Clock | None = None,
    trusted_proxy_header: str | None = None,
) -> TestClient:
    routes = make_consent_routes(
        provider,
        pass_hash,
        max_attempts=5,
        lockout_seconds=300,
        now=clock if clock is not None else Clock(),
        trusted_proxy_header=trusted_proxy_header,
    )
    app = Starlette(routes=routes)
    return TestClient(app, follow_redirects=False)


def _csrf(client: TestClient, pending_id: str = PENDING) -> str:
    page = client.get("/consent", params={"req": pending_id})
    match = re.search(r'name="csrf" value="([^"]+)"', page.text)
    assert match is not None, "csrf field missing from consent page"
    return match.group(1)


def _form(csrf: str, action: str = "approve", passphrase: str = PASSPHRASE) -> dict[str, str]:
    return {
        "req": PENDING,
        "csrf": csrf,
        "action": action,
        "passphrase": passphrase,
    }


# --- Passphrase helpers ----------------------------------------------------------------------


def test_hash_and_verify_round_trip(pass_hash: str) -> None:
    assert pass_hash.startswith("scrypt$16384$8$1$")
    assert verify_passphrase(PASSPHRASE, pass_hash)
    assert not verify_passphrase(WRONG, pass_hash)


def test_hashes_use_fresh_salts() -> None:
    assert hash_passphrase(PASSPHRASE) != hash_passphrase(PASSPHRASE)


@pytest.mark.parametrize(
    "stored",
    [
        "",
        "garbage",
        "scrypt$16384$8$1$onlyfour",
        "bcrypt$16384$8$1$AAAA$AAAA",
        "scrypt$notanint$8$1$AAAA$AAAA",
        "scrypt$16384$8$1$!!!notb64!!!$AAAA",
        "scrypt$16384$8$1$AAAA$",
        "scrypt$3$8$1$AAAA$AAAA",
    ],
)
def test_malformed_stored_hash_is_false_not_error(stored: str) -> None:
    assert verify_passphrase(PASSPHRASE, stored) is False


def test_short_passphrase_is_rejected() -> None:
    with pytest.raises(ValueError):
        hash_passphrase("eleven char")  # 11 characters


# --- GET /consent ----------------------------------------------------------------------------


def test_get_valid_request_shows_page(provider: FakeProvider, pass_hash: str) -> None:
    r = _client(provider, pass_hash).get("/consent", params={"req": PENDING})
    assert r.status_code == 200
    assert "Example Client" in r.text
    assert "client.example" in r.text
    assert "corpus:search" in r.text
    assert 'type="password"' in r.text
    assert 'autocomplete="off"' in r.text
    assert "<script" not in r.text


def test_get_unknown_request_is_400(provider: FakeProvider, pass_hash: str) -> None:
    r = _client(provider, pass_hash).get("/consent", params={"req": "nope"})
    assert r.status_code == 400
    assert "This authorization request is invalid or expired." in r.text


def test_get_missing_req_is_400(provider: FakeProvider, pass_hash: str) -> None:
    r = _client(provider, pass_hash).get("/consent")
    assert r.status_code == 400


def test_get_expired_request_is_400(provider: FakeProvider, pass_hash: str) -> None:
    client = _client(provider, pass_hash)
    assert client.get("/consent", params={"req": PENDING}).status_code == 200
    del provider.pending[PENDING]  # the provider expired it
    r = client.get("/consent", params={"req": PENDING})
    assert r.status_code == 400
    assert "invalid or expired" in r.text


def test_client_name_is_escaped(provider: FakeProvider, pass_hash: str) -> None:
    # Concept: dynamic client registration lets any site pick its own name. It must not run.
    provider.pending[PENDING].client_name = "<script>alert(1)</script>"
    r = _client(provider, pass_hash).get("/consent", params={"req": PENDING})
    assert "<script>alert(1)</script>" not in r.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in r.text


# --- CSRF ------------------------------------------------------------------------------------


def test_post_missing_csrf_is_403(provider: FakeProvider, pass_hash: str) -> None:
    client = _client(provider, pass_hash)
    r = client.post(
        "/consent", data={"req": PENDING, "action": "approve", "passphrase": PASSPHRASE}
    )
    assert r.status_code == 403
    assert provider.approved == []


def test_post_wrong_csrf_is_403(provider: FakeProvider, pass_hash: str) -> None:
    client = _client(provider, pass_hash)
    r = client.post("/consent", data=_form("0" * 64))
    assert r.status_code == 403
    assert provider.approved == []


def test_csrf_token_from_other_request_is_rejected(provider: FakeProvider, pass_hash: str) -> None:
    provider.add(FakePending(pending_id="req-other", client_name="B", redirect_host="b.example"))
    client = _client(provider, pass_hash)
    other = _csrf(client, "req-other")
    r = client.post("/consent", data=_form(other))
    assert r.status_code == 403
    assert provider.approved == []


# --- POST approve ----------------------------------------------------------------------------


def test_wrong_passphrase_is_401_and_not_approved(provider: FakeProvider, pass_hash: str) -> None:
    client = _client(provider, pass_hash)
    r = client.post("/consent", data=_form(_csrf(client), passphrase=WRONG))
    assert r.status_code == 401
    assert "Wrong passphrase." in r.text
    assert provider.approved == []
    assert PENDING in provider.pending  # still waiting for a decision


def test_correct_passphrase_redirects_303(provider: FakeProvider, pass_hash: str) -> None:
    client = _client(provider, pass_hash)
    r = client.post("/consent", data=_form(_csrf(client)))
    assert r.status_code == 303
    assert r.headers["location"] == REDIRECT
    assert provider.approved == [PENDING]


def test_approve_unknown_pending_is_400_without_checking_passphrase(
    provider: FakeProvider, pass_hash: str
) -> None:
    client = _client(provider, pass_hash)
    csrf = _csrf(client)
    del provider.pending[PENDING]
    r = client.post("/consent", data=_form(csrf))
    assert r.status_code == 400
    assert provider.approved == []


# --- Lockout ---------------------------------------------------------------------------------


def test_lockout_after_five_wrong_tries(provider: FakeProvider, pass_hash: str) -> None:
    clock = Clock()
    client = _client(provider, pass_hash, clock)
    csrf = _csrf(client)
    for _ in range(4):
        assert client.post("/consent", data=_form(csrf, passphrase=WRONG)).status_code == 401
    # The fifth wrong try is still answered 401; it is the one that starts the lock.
    assert client.post("/consent", data=_form(csrf, passphrase=WRONG)).status_code == 401
    # The sixth attempt is refused before the passphrase is checked.
    r = client.post("/consent", data=_form(csrf, passphrase=WRONG))
    assert r.status_code == 429
    assert "retry-after" in r.headers


def test_locked_out_even_with_right_passphrase(provider: FakeProvider, pass_hash: str) -> None:
    clock = Clock()
    client = _client(provider, pass_hash, clock)
    csrf = _csrf(client)
    for _ in range(5):
        client.post("/consent", data=_form(csrf, passphrase=WRONG))
    r = client.post("/consent", data=_form(csrf, passphrase=PASSPHRASE))
    assert r.status_code == 429
    assert provider.approved == []


def test_lockout_unlocks_after_window(provider: FakeProvider, pass_hash: str) -> None:
    clock = Clock()
    client = _client(provider, pass_hash, clock)
    csrf = _csrf(client)
    for _ in range(5):
        client.post("/consent", data=_form(csrf, passphrase=WRONG))
    clock.t += 299
    assert client.post("/consent", data=_form(csrf)).status_code == 429
    clock.t += 2  # past the 300 second window
    r = client.post("/consent", data=_form(csrf))
    assert r.status_code == 303
    assert provider.approved == [PENDING]


def test_success_clears_failure_counter(provider: FakeProvider, pass_hash: str) -> None:
    clock = Clock()
    client = _client(provider, pass_hash, clock)
    csrf = _csrf(client)
    for _ in range(4):
        client.post("/consent", data=_form(csrf, passphrase=WRONG))
    # A success before the lock resets the count, so four more misses do not lock.
    provider.add(FakePending(pending_id=PENDING, client_name="x", redirect_host="x.example"))
    assert client.post("/consent", data=_form(csrf)).status_code == 303
    provider.add(FakePending(pending_id=PENDING, client_name="x", redirect_host="x.example"))
    for _ in range(4):
        assert client.post("/consent", data=_form(csrf, passphrase=WRONG)).status_code == 401


def test_failures_outside_window_do_not_accumulate(provider: FakeProvider, pass_hash: str) -> None:
    clock = Clock()
    client = _client(provider, pass_hash, clock)
    csrf = _csrf(client)
    for _ in range(4):
        client.post("/consent", data=_form(csrf, passphrase=WRONG))
    clock.t += 301  # the old failures have aged out of the window
    assert client.post("/consent", data=_form(csrf, passphrase=WRONG)).status_code == 401
    assert client.post("/consent", data=_form(csrf)).status_code == 303


# --- Lockout key: socket IP by default, forwarded header only when trusted --------------------


def _wrong_with_header(client: TestClient, csrf: str, value: str | None) -> int:
    headers = {"X-Forwarded-For": value} if value is not None else {}
    return client.post("/consent", data=_form(csrf, passphrase=WRONG), headers=headers).status_code


def test_default_lockout_ignores_forwarded_header(provider: FakeProvider, pass_hash: str) -> None:
    # Concept: by default a forwarded header is not evidence of anything. Rotating it per attempt
    # must not dodge the lockout, because the socket IP (the same for every attempt) is the key.
    client = _client(provider, pass_hash)
    csrf = _csrf(client)
    for i in range(5):
        assert _wrong_with_header(client, csrf, f"198.51.100.{i}") == 401
    assert _wrong_with_header(client, csrf, "203.0.113.200") == 429
    assert client.post("/consent", data=_form(csrf)).status_code == 429


def test_trusted_header_keys_lockout_per_forwarded_client(
    provider: FakeProvider, pass_hash: str
) -> None:
    client = _client(provider, pass_hash, trusted_proxy_header="X-Forwarded-For")
    csrf = _csrf(client)
    for _ in range(5):
        _wrong_with_header(client, csrf, "203.0.113.7")
    assert _wrong_with_header(client, csrf, "203.0.113.7") == 429
    # A different forwarded client is not locked out by the first client's failures.
    r = client.post("/consent", data=_form(csrf), headers={"X-Forwarded-For": "198.51.100.9"})
    assert r.status_code == 303
    assert provider.approved == [PENDING]


def test_trusted_header_uses_first_value_of_list(provider: FakeProvider, pass_hash: str) -> None:
    client = _client(provider, pass_hash, trusted_proxy_header="X-Forwarded-For")
    csrf = _csrf(client)
    for _ in range(5):
        _wrong_with_header(client, csrf, "203.0.113.7, 10.0.0.1")
    # Same first value, different trailing hops: same lockout bucket.
    assert _wrong_with_header(client, csrf, "203.0.113.7") == 429


def test_trusted_header_absent_falls_back_to_socket_ip(
    provider: FakeProvider, pass_hash: str
) -> None:
    client = _client(provider, pass_hash, trusted_proxy_header="X-Forwarded-For")
    csrf = _csrf(client)
    for _ in range(5):
        _wrong_with_header(client, csrf, None)
    assert _wrong_with_header(client, csrf, None) == 429
    # An empty header value is also treated as absent.
    assert _wrong_with_header(client, csrf, "") == 429


def test_trusted_header_name_is_case_insensitive(provider: FakeProvider, pass_hash: str) -> None:
    client = _client(provider, pass_hash, trusted_proxy_header="x-forwarded-for")
    csrf = _csrf(client)
    for _ in range(5):
        _wrong_with_header(client, csrf, "203.0.113.7")
    assert _wrong_with_header(client, csrf, "203.0.113.7") == 429


# --- Deny ------------------------------------------------------------------------------------


def test_deny_needs_no_passphrase(provider: FakeProvider, pass_hash: str) -> None:
    client = _client(provider, pass_hash)
    r = client.post("/consent", data=_form(_csrf(client), action="deny", passphrase=""))
    assert r.status_code == 303
    assert provider.denied == [PENDING]
    assert provider.approved == []


def test_deny_still_requires_csrf(provider: FakeProvider, pass_hash: str) -> None:
    client = _client(provider, pass_hash)
    r = client.post("/consent", data=_form("bad", action="deny", passphrase=""))
    assert r.status_code == 403
    assert provider.denied == []


# --- Headers ---------------------------------------------------------------------------------


def test_security_headers_on_every_response_kind(provider: FakeProvider, pass_hash: str) -> None:
    client = _client(provider, pass_hash)
    responses = [
        client.get("/consent", params={"req": PENDING}),  # 200 page
        client.get("/consent", params={"req": "nope"}),  # 400
        client.post("/consent", data=_form("bad")),  # 403
        client.post("/consent", data=_form(_csrf(client), passphrase=WRONG)),  # 401
        client.post("/consent", data=_form(_csrf(client))),  # 303
    ]
    for r in responses:
        for name, value in SECURITY_HEADERS.items():
            assert r.headers[name] == value, (r.status_code, name)
    assert "default-src 'none'" in SECURITY_HEADERS["Content-Security-Policy"]
    assert SECURITY_HEADERS["X-Frame-Options"] == "DENY"
    assert SECURITY_HEADERS["Cache-Control"] == "no-store"
    assert SECURITY_HEADERS["Referrer-Policy"] == "no-referrer"
