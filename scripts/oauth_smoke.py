"""End-to-end smoke test for the OAuth mode of the MCP server (the claude.ai connector path).

What: acts like a web connector would. It reads the discovery documents, registers a client,
runs the PKCE authorization-code flow through the owner's consent page, calls MCP over /mcp with
the token, rotates the refresh token, and checks two failure cases. Every step is a real HTTP
request, so it tests what a client actually sees.

Why: unit tests can pass while the wiring between the SDK routes, the consent page and the
provider is wrong. Only a full run through HTTP shows that. This script never imports the
server code; it talks to it over HTTP, the same way claude.ai would.

How to run (the server must already run in OAuth mode, see Doc/MCP.md):
    uv run python scripts/oauth_smoke.py --base-url https://<tunnel-host>
    OAUTH_SMOKE_PASSPHRASE=... uv run python scripts/oauth_smoke.py --base-url https://<tunnel-host>

Use the issuer URL as --base-url. The client follows the endpoint URLs that the server
advertises in its metadata, so a base URL that differs from the issuer would test the wrong host.
Exit code 0 when every step passes, 1 when any step fails. The passphrase is never printed.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import secrets
import sys
from collections.abc import Callable
from dataclasses import dataclass
from html import unescape
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

import httpx

# Concept: the redirect URI is a placeholder. The server only checks that it matches the one
# registered and used at /authorize and /token. Nothing listens on port 9, and this script does
# not follow redirects, so the browser-style hop to it never happens. We read the Location header.
REDIRECT_URI = "http://127.0.0.1:9/cb"
PROTOCOL_VERSION = "2025-06-18"
MCP_ACCEPT = "application/json, text/event-stream"
PASSPHRASE_ENV = "OAUTH_SMOKE_PASSPHRASE"

INPUT_OR_BUTTON_TAG = re.compile(r"<(?:input|button)\b[^>]*>", re.IGNORECASE)
FORM_TAG = re.compile(r"<form\b[^>]*>", re.IGNORECASE)
ATTRIBUTE = re.compile(r'([\w-]+)\s*=\s*"([^"]*)"')


class SmokeError(Exception):
    """A step failed. The message says what was expected and what came back."""


def make_pkce() -> tuple[str, str]:
    """Return (verifier, challenge) for PKCE with the S256 method (RFC 7636)."""
    # Concept: PKCE. The verifier is a secret that only this client knows. Only its SHA-256 hash,
    # the challenge, goes to /authorize. At /token the server hashes the verifier it receives and
    # compares it. A stolen authorization code is useless without the verifier.
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode()).digest()
    challenge = base64.urlsafe_b64encode(digest).decode().rstrip("=")
    return verifier, challenge


def parse_consent_form(page: str) -> tuple[str | None, dict[str, str], str | None]:
    """Read the consent form: its action, its hidden fields and the passphrase field's name.

    Returns (action, fields, passphrase_field). The fields include hidden inputs (csrf, req) and
    the submit button named 'approve' if the form has one.
    """
    # Concept: we parse HTML with a regex only because the page is ours and small. A real HTML
    # parser would be safer on arbitrary pages. Attribute order does not matter here.
    action: str | None = None
    form_match = FORM_TAG.search(page)
    if form_match:
        attrs = dict(ATTRIBUTE.findall(form_match.group(0)))
        action = unescape(attrs["action"]) if "action" in attrs else None

    fields: dict[str, str] = {}
    passphrase_field: str | None = None
    for tag in INPUT_OR_BUTTON_TAG.findall(page):
        attrs = {key.lower(): unescape(value) for key, value in ATTRIBUTE.findall(tag)}
        name = attrs.get("name")
        if not name:
            continue
        kind = attrs.get("type", "submit" if tag.lower().startswith("<button") else "text").lower()
        value = attrs.get("value", "")
        if kind == "hidden":
            fields[name] = value
        elif kind == "password":
            passphrase_field = name
        elif kind in ("submit", "button") and "approve" in value.lower():
            fields[name] = value
    return action, fields, passphrase_field


@dataclass
class Tokens:
    access_token: str
    refresh_token: str


class Smoke:
    """Holds the state of one run: the client, the tokens and the MCP session."""

    def __init__(self, http: httpx.Client, base: str, passphrase: str) -> None:
        self.http = http
        self.base = base
        self.passphrase = passphrase
        self.meta: dict[str, Any] = {}
        self.client_id: str | None = None
        self.client_secret: str | None = None
        self.tokens: Tokens | None = None
        self.old_refresh_token: str | None = None
        self.session_id: str | None = None

    # ----- helpers -------------------------------------------------------------------------

    def token_body(self, data: dict[str, str]) -> dict[str, str]:
        """Add the client identity to a /token form. A public client sends only client_id."""
        body = {**data, "client_id": self.client_id or ""}
        if self.client_secret:
            body["client_secret"] = self.client_secret
        return body

    def approve_consent(self, challenge: str, state: str) -> tuple[str, str]:
        """Run /authorize, the consent page and the approval. Return (code, returned_state)."""
        # Concept: the authorization endpoint does not issue a code by itself. It redirects to a
        # consent page, where the owner types the passphrase. Only then does the redirect carry a
        # code. That is the gate that stops a stranger's registered client from getting a token.
        params = {
            "response_type": "code",
            "client_id": self.client_id or "",
            "redirect_uri": REDIRECT_URI,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state,
            "resource": f"{self.base}/mcp",
        }
        auth_url = str(self.meta["authorization_endpoint"])
        first = self.http.get(auth_url, params=params)
        if not 300 <= first.status_code < 400 or "location" not in first.headers:
            raise SmokeError(
                f"/authorize expected a redirect, got {first.status_code}: {first.text[:200]}"
            )
        consent_url = urljoin(auth_url, first.headers["location"])

        page = self.http.get(consent_url)
        if page.status_code != 200:
            raise SmokeError(f"consent page GET returned {page.status_code}")
        action, fields, passphrase_field = parse_consent_form(page.text)
        for required in ("csrf", "req"):
            if required not in fields:
                raise SmokeError(
                    f"consent form has no hidden '{required}' field (found {sorted(fields)})"
                )
        fields[passphrase_field or "passphrase"] = self.passphrase

        post_url = urljoin(consent_url, action) if action else consent_url
        decision = self.http.post(post_url, data=fields)
        if not 300 <= decision.status_code < 400 or "location" not in decision.headers:
            raise SmokeError(
                f"approval expected a redirect, got {decision.status_code}. "
                "A 200 here usually means a wrong passphrase or a rejected CSRF token."
            )
        query = parse_qs(urlparse(decision.headers["location"]).query)
        if "code" not in query:
            raise SmokeError(f"redirect has no code (error={query.get('error')})")
        return query["code"][0], query.get("state", [""])[0]

    def exchange(self, data: dict[str, str]) -> httpx.Response:
        return self.http.post(str(self.meta["token_endpoint"]), data=self.token_body(data))

    def mcp_post(self, payload: dict[str, Any], token: str | None) -> httpx.Response:
        headers = {
            "Accept": MCP_ACCEPT,
            "Content-Type": "application/json",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        # Concept: the session id ties later requests to the session created by initialize.
        if self.session_id:
            headers["mcp-session-id"] = self.session_id
        return self.http.post(f"{self.base}/mcp", json=payload, headers=headers)

    @staticmethod
    def read_jsonrpc(response: httpx.Response, want_id: int) -> dict[str, Any]:
        """Read one JSON-RPC reply. It is plain JSON or an SSE stream of 'data:' lines."""
        # Concept: streamable HTTP lets the server answer with either a JSON body or an SSE stream.
        # In a stream, each event carries its JSON on a 'data:' line. We take the one with our id.
        if response.headers.get("content-type", "").startswith("text/event-stream"):
            for line in response.text.splitlines():
                if line.startswith("data:"):
                    message = json.loads(line[len("data:") :].strip())
                    if message.get("id") == want_id:
                        return dict(message)
            raise SmokeError(f"no reply with id {want_id} in the SSE stream")
        return dict(response.json())

    # ----- steps (each returns a short detail string, or raises SmokeError) ----------------

    def protected_resource(self) -> str:
        # Concept: RFC 9728 puts the metadata at a path that includes the resource path (/mcp).
        # Some clients also probe the root form, so we accept either and say which one answered.
        for path in (
            "/.well-known/oauth-protected-resource/mcp",
            "/.well-known/oauth-protected-resource",
        ):
            response = self.http.get(f"{self.base}{path}")
            if response.status_code == 200:
                data = response.json()
                servers = data.get("authorization_servers") or []
                if not servers:
                    raise SmokeError(f"{path} has no authorization_servers")
                return f"{path} lists {servers}"
        raise SmokeError("neither protected-resource metadata path returned 200")

    def authorization_server(self) -> str:
        # Concept: RFC 8414 discovery. The client learns every endpoint from this one document.
        response = self.http.get(f"{self.base}/.well-known/oauth-authorization-server")
        if response.status_code != 200:
            raise SmokeError(f"metadata returned {response.status_code}")
        self.meta = dict(response.json())
        for key in ("authorization_endpoint", "token_endpoint", "registration_endpoint"):
            if key not in self.meta:
                raise SmokeError(f"metadata has no {key}")
        if "S256" not in self.meta.get("code_challenge_methods_supported", []):
            raise SmokeError("S256 is not advertised in code_challenge_methods_supported")
        return f"issuer {self.meta.get('issuer')}"

    def unauthenticated_401(self) -> str:
        # Concept: a request without a token must get 401 and a WWW-Authenticate header. The
        # header's resource_metadata value is how a client finds the discovery document above.
        response = self.mcp_post({"jsonrpc": "2.0", "id": 0, "method": "ping"}, token=None)
        if response.status_code != 401:
            raise SmokeError(f"expected 401, got {response.status_code}")
        challenge = response.headers.get("www-authenticate", "")
        if not challenge.lower().startswith("bearer"):
            raise SmokeError(f"WWW-Authenticate is not Bearer: {challenge!r}")
        if "resource_metadata=" not in challenge:
            raise SmokeError(f"WWW-Authenticate has no resource_metadata: {challenge!r}")
        return "401 with Bearer and resource_metadata"

    def register_client(self) -> str:
        # Concept: dynamic client registration (RFC 7591). The connector asks for an identity at
        # runtime, so the owner does not have to paste a client id and secret. "none" means a
        # public client: it proves itself with PKCE instead of a secret.
        registration = {
            "client_name": "oauth-smoke",
            "redirect_uris": [REDIRECT_URI],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        }
        response = self.http.post(str(self.meta["registration_endpoint"]), json=registration)
        if response.status_code not in (200, 201):
            raise SmokeError(f"registration returned {response.status_code}: {response.text[:200]}")
        data = response.json()
        self.client_id = str(data["client_id"])
        self.client_secret = data.get("client_secret")
        return f"client_id issued ({len(self.client_id)} chars)"

    def authorize_and_exchange(self) -> str:
        verifier, challenge = make_pkce()
        state = secrets.token_urlsafe(16)
        code, returned_state = self.approve_consent(challenge, state)
        if returned_state != state:
            raise SmokeError("state in the redirect does not match the one sent")
        response = self.exchange(
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": REDIRECT_URI,
                "code_verifier": verifier,
                "resource": f"{self.base}/mcp",
            }
        )
        if response.status_code != 200:
            raise SmokeError(f"/token returned {response.status_code}: {response.text[:200]}")
        data = response.json()
        self.tokens = Tokens(data["access_token"], data["refresh_token"])
        return "state matched, tokens issued"

    def mcp_initialize_and_list(self) -> str:
        if not self.tokens:
            raise SmokeError("no access token (an earlier step failed)")
        init = self.mcp_post(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "oauth-smoke", "version": "0.1"},
                },
            },
            self.tokens.access_token,
        )
        if init.status_code != 200:
            raise SmokeError(f"initialize returned {init.status_code}")
        self.session_id = init.headers.get("mcp-session-id")
        init_reply = self.read_jsonrpc(init, 1)
        if "result" not in init_reply:
            raise SmokeError(f"initialize has no result: {init_reply.get('error')}")

        # Concept: after initialize, the client sends a notification (no id, no reply body).
        notified = self.mcp_post(
            {"jsonrpc": "2.0", "method": "notifications/initialized"}, self.tokens.access_token
        )
        if notified.status_code not in (200, 202):
            raise SmokeError(f"initialized notification returned {notified.status_code}")

        listed = self.mcp_post(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            self.tokens.access_token,
        )
        if listed.status_code != 200:
            raise SmokeError(f"tools/list returned {listed.status_code}")
        tools = self.read_jsonrpc(listed, 2).get("result", {}).get("tools", [])
        if not tools:
            raise SmokeError("tools/list returned no tools")
        names = ", ".join(sorted(t.get("name", "?") for t in tools))
        return f"session {'yes' if self.session_id else 'none'}; tools: {names}"

    def refresh_rotates(self) -> str:
        if not self.tokens:
            raise SmokeError("no tokens (an earlier step failed)")
        old = self.tokens.refresh_token
        response = self.exchange({"grant_type": "refresh_token", "refresh_token": old})
        if response.status_code != 200:
            raise SmokeError(f"refresh returned {response.status_code}: {response.text[:200]}")
        data = response.json()
        if data["refresh_token"] == old:
            raise SmokeError("refresh returned the same refresh token: no rotation")
        self.old_refresh_token = old
        self.tokens = Tokens(data["access_token"], data["refresh_token"])
        return "new access and refresh tokens issued"

    def old_refresh_rejected(self) -> str:
        # Concept: rotation. Each refresh token works once. If an old one is replayed, a stolen
        # copy stops working as soon as the real client refreshes.
        if not self.old_refresh_token:
            raise SmokeError("no old refresh token (an earlier step failed)")
        response = self.exchange(
            {"grant_type": "refresh_token", "refresh_token": self.old_refresh_token}
        )
        error = response.json().get("error") if response.status_code == 400 else None
        if error != "invalid_grant":
            raise SmokeError(f"expected 400 invalid_grant, got {response.status_code} {error}")
        return "400 invalid_grant"

    def wrong_verifier_fails(self) -> str:
        # Concept: a fresh code must still fail when the verifier does not match its challenge.
        # Checking the exact error (invalid_grant) shows PKCE is the reason, not a general outage.
        _, challenge = make_pkce()
        wrong_verifier, _ = make_pkce()
        code, _ = self.approve_consent(challenge, "pkce-check")
        response = self.exchange(
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": REDIRECT_URI,
                "code_verifier": wrong_verifier,
                "resource": f"{self.base}/mcp",
            }
        )
        error = response.json().get("error") if response.status_code == 400 else None
        if error != "invalid_grant":
            raise SmokeError(f"expected 400 invalid_grant, got {response.status_code} {error}")
        return "400 invalid_grant (incorrect code_verifier)"


def run_step(name: str, step: Callable[[], str], failures: list[str]) -> None:
    """Run one step, print PASS or FAIL, and never let one failure stop the rest."""
    try:
        detail = step()
    except (SmokeError, httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        failures.append(name)
        print(f"FAIL  {name}: {exc}")
        return
    print(f"PASS  {name}: {detail}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--base-url", required=True, help="the server's issuer URL, e.g. https://<tunnel-host>"
    )
    parser.add_argument(
        "--passphrase",
        default=None,
        help=f"owner passphrase; if absent, read from the {PASSPHRASE_ENV} environment variable",
    )
    args = parser.parse_args()

    passphrase = args.passphrase or os.environ.get(PASSPHRASE_ENV)
    if not passphrase:
        print(f"No passphrase: pass --passphrase or set {PASSPHRASE_ENV}.")
        return 1

    base = args.base_url.rstrip("/")
    failures: list[str] = []
    # Concept: follow_redirects=False. We need the Location header of each redirect, not the page
    # it points to. Following it would call the fake redirect URI, which is not a real service.
    with httpx.Client(follow_redirects=False, timeout=20.0) as http:
        smoke = Smoke(http, base, passphrase)
        run_step("protected-resource metadata", smoke.protected_resource, failures)
        run_step("authorization-server metadata", smoke.authorization_server, failures)
        run_step("unauthenticated /mcp returns 401", smoke.unauthenticated_401, failures)
        run_step("dynamic client registration", smoke.register_client, failures)
        run_step("authorize, consent, token (PKCE S256)", smoke.authorize_and_exchange, failures)
        run_step(
            "MCP initialize and tools/list with token", smoke.mcp_initialize_and_list, failures
        )
        run_step("refresh grant rotates the refresh token", smoke.refresh_rotates, failures)
        run_step("old refresh token is rejected", smoke.old_refresh_rejected, failures)
        run_step("wrong code_verifier is rejected", smoke.wrong_verifier_fails, failures)

    total = 9
    print(f"\n{total - len(failures)} of {total} steps passed.")
    if failures:
        print("Failed: " + ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
