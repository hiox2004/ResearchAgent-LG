"""Consent page for the MCP OAuth flow: a human approves or denies a client's request.

What: two Starlette routes, GET /consent?req=<id> (show the request) and POST /consent (approve
with a passphrase, or deny). The page names the client, the host it will redirect to, and the
scopes, then asks for the passphrase.

Why: OAuth lets a client ask for access on your behalf. The only safe approver is you, so the
approval must prove it is you (a passphrase) and must come from the page you were shown (CSRF
token). Dynamic client registration means ANY website can name itself, so the client name is
untrusted text and is escaped before it reaches the page.

How it fits: the OAuth provider (mcp_server/oauth_provider.py) owns the pending requests. This
module only talks to it through the `ConsentProvider` protocol below, so the two can be built
and tested apart.

Limits (honest):
- The lockout counter lives in memory, per process, keyed by client IP. A restart clears it. A
  reverse proxy or tunnel makes every request come from the proxy's IP, so the lockout would
  then lock everyone out together. By default we key on the socket IP and ignore forwarded
  headers (any caller can forge them). An operator behind a tunnel can opt in with
  `trusted_proxy_header`, but only if the proxy overwrites that header. See ADR 006.
- Passphrase verification is a single shared secret, not a user account system.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import math
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import parse_qs

from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response
from starlette.routing import Route

# --- Provider interface (implemented by oauth_provider.py; faked in tests) -------------------


class PendingInfo(Protocol):
    """What the consent page needs to know about one pending authorization request."""

    @property
    def pending_id(self) -> str: ...

    @property
    def client_name(self) -> str: ...

    @property
    def redirect_host(self) -> str: ...

    @property
    def scopes(self) -> list[str]: ...


class ConsentProvider(Protocol):
    """The part of the OAuth provider this page calls.

    `get_pending` returns None for unknown or expired requests. `approve` and `deny` return the
    URL to send the browser to (the client's redirect URI), and raise KeyError if the request
    vanished between the page load and the click.
    """

    def get_pending(self, pending_id: str) -> PendingInfo | None: ...

    async def approve(self, pending_id: str) -> str: ...

    async def deny(self, pending_id: str) -> str: ...


# --- Passphrase hashing ----------------------------------------------------------------------

# Concept: a passphrase is a low-entropy secret, so we store a slow, salted hash, never the text.
# scrypt is memory-hard: each guess needs ~16 MiB of RAM, which makes GPU cracking expensive.
_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SALT_BYTES = 16
_DKLEN = 32
_MIN_PASSPHRASE_CHARS = 12


def hash_passphrase(passphrase: str) -> str:
    """Return 'scrypt$<n>$<r>$<p>$<salt_b64>$<hash_b64>' for a new random salt."""
    if len(passphrase) < _MIN_PASSPHRASE_CHARS:
        raise ValueError(f"passphrase must be at least {_MIN_PASSPHRASE_CHARS} characters")
    # Concept: a fresh random salt per hash means two equal passphrases store different values,
    # and one precomputed table cannot be reused across them.
    salt = secrets.token_bytes(_SALT_BYTES)
    digest = hashlib.scrypt(
        passphrase.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_DKLEN,
    )
    return "scrypt${}${}${}${}${}".format(
        _SCRYPT_N,
        _SCRYPT_R,
        _SCRYPT_P,
        base64.b64encode(salt).decode("ascii"),
        base64.b64encode(digest).decode("ascii"),
    )


def verify_passphrase(candidate: str, stored: str) -> bool:
    """True if `candidate` matches the stored hash. Never raises; bad input is just False."""
    if not isinstance(stored, str):
        return False
    try:
        scheme, n, r, p, salt_b64, hash_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        salt = base64.b64decode(salt_b64, validate=True)
        expected = base64.b64decode(hash_b64, validate=True)
        if not expected:
            return False
        # Concept: the cost parameters come from the stored string, so the same function can
        # verify hashes made with different settings later.
        actual = hashlib.scrypt(
            candidate.encode("utf-8"),
            salt=salt,
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False
    # Concept: constant-time comparison, so response timing does not reveal matching bytes.
    return hmac.compare_digest(actual, expected)


# --- Page and headers ------------------------------------------------------------------------

# Browsers apply `form-action` to the redirect that follows a form POST as well as to the POST
# itself. After approval the browser is redirected to the client's redirect URI, so form-action
# has to allow that target. It allows any http(s) origin; the redirect URI is validated by the
# OAuth provider, not here. Non-http(s) redirect schemes would be blocked by this policy.
SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; form-action 'self' https: http:"
    ),
    "X-Frame-Options": "DENY",
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
}

_STYLE = """
body { font-family: system-ui, sans-serif; background: #f5f5f4; color: #1c1917; margin: 0; }
main { max-width: 32rem; margin: 3rem auto; background: #fff; padding: 2rem;
       border-radius: 0.75rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
code { word-break: break-all; }
.error { color: #b91c1c; font-weight: 600; }
button { font-size: 1rem; padding: 0.5rem 1.25rem; margin-right: 0.5rem; border-radius: 0.4rem; }
input[type=password] { font-size: 1rem; padding: 0.4rem; width: 100%; box-sizing: border-box; }
label { display: block; margin: 1rem 0; }
"""


def _html_response(body: str, status: int = 200) -> HTMLResponse:
    return HTMLResponse(body, status_code=status, headers=SECURITY_HEADERS)


def _shell(inner: str) -> str:
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        "<title>Authorize access</title>"
        f"<style>{_STYLE}</style></head><body><main>{inner}</main></body></html>"
    )


def _invalid_page() -> HTMLResponse:
    body = _shell("<p>This authorization request is invalid or expired.</p>")
    return _html_response(body, status=400)


def _consent_page(info: PendingInfo, pending_id: str, csrf: str, error: str | None = None) -> str:
    # Concept: EVERY interpolated value goes through html.escape. client_name is written by the
    # party asking for access, so it may contain markup such as <script>.
    scopes = "".join(f"<li><code>{html.escape(s)}</code></li>" for s in info.scopes)
    scope_block = f"<ul>{scopes}</ul>" if scopes else "<p>(no scopes listed)</p>"
    error_block = f'<p class="error">{html.escape(error)}</p>' if error else ""
    inner = (
        "<h1>Authorize access</h1>"
        f"<p><strong>{html.escape(info.client_name)}</strong> wants to access your "
        "research-agent corpus search.</p>"
        f"<p>After approval it will redirect to: <code>{html.escape(info.redirect_host)}</code></p>"
        f"<p>Requested scopes:</p>{scope_block}"
        f"{error_block}"
        '<form method="post" action="/consent" autocomplete="off">'
        f'<input type="hidden" name="req" value="{html.escape(pending_id, quote=True)}">'
        f'<input type="hidden" name="csrf" value="{html.escape(csrf, quote=True)}">'
        '<label>Passphrase<input type="password" name="passphrase" autocomplete="off"></label>'
        '<button type="submit" name="action" value="approve">Approve</button>'
        '<button type="submit" name="action" value="deny">Deny</button>'
        "</form>"
    )
    return _shell(inner)


# --- Lockout state ---------------------------------------------------------------------------


@dataclass
class _Failures:
    count: int
    window_start: float
    locked_until: float | None = None


# --- Routes ----------------------------------------------------------------------------------

_MAX_BODY_BYTES = 8192


def _field(form: dict[str, list[str]], name: str) -> str:
    values = form.get(name)
    return values[0] if values else ""


def make_consent_routes(
    provider: ConsentProvider,
    passphrase_hash: str,
    *,
    max_attempts: int = 5,
    lockout_seconds: int = 300,
    now: Callable[[], float] = time.monotonic,
    trusted_proxy_header: str | None = None,
) -> list[Route]:
    """Build GET /consent and POST /consent bound to one provider and one passphrase hash.

    `trusted_proxy_header` (default None) names a header, such as "X-Forwarded-For", that a
    reverse proxy or tunnel sets. When it is set, the lockout is keyed on the first value of
    that header. When it is None, or the header is absent or empty, the socket IP is used.
    """
    # Concept: a per-process random secret. The CSRF token is an HMAC of the request id under
    # this secret, so a page from another site cannot forge a valid token: it cannot know the
    # secret. A restart invalidates old pages, which is acceptable for a consent screen.
    server_secret = secrets.token_bytes(32)
    failures: dict[str, _Failures] = {}

    def csrf_token(pending_id: str) -> str:
        return hmac.new(server_secret, pending_id.encode("utf-8"), hashlib.sha256).hexdigest()

    def client_key(request: Request) -> str:
        # Concept: a forwarded header is only a claim. It is read ONLY when the operator names it
        # as trusted, because a direct caller can send any value. Taking the first comma-separated
        # value follows the spec's "original client" convention. If the proxy appends rather than
        # overwrites, a caller can forge that first value, so the operator must enable this only
        # for a proxy that overwrites the header.
        if trusted_proxy_header is not None:
            raw = request.headers.get(trusted_proxy_header, "")
            first = raw.split(",", 1)[0].strip()
            if first:
                return first
        return request.client.host if request.client else "unknown"

    def lock_remaining(key: str) -> float | None:
        state = failures.get(key)
        if state is None or state.locked_until is None:
            return None
        remaining = state.locked_until - now()
        if remaining <= 0:
            del failures[key]  # the lockout window has passed: start fresh
            return None
        return remaining

    def record_failure(key: str) -> None:
        t = now()
        state = failures.get(key)
        # Concept: a sliding window. Failures older than lockout_seconds stop counting, so a
        # slow typo does not lock someone out forever.
        if state is None or t - state.window_start >= lockout_seconds:
            state = _Failures(count=0, window_start=t)
            failures[key] = state
        state.count += 1
        if state.count >= max_attempts:
            state.locked_until = t + lockout_seconds

    async def get_consent(request: Request) -> Response:
        pending_id = request.query_params.get("req", "")
        info = provider.get_pending(pending_id) if pending_id else None
        if info is None:
            return _invalid_page()
        page = _consent_page(info, pending_id, csrf_token(pending_id))
        return _html_response(page)

    async def post_consent(request: Request) -> Response:
        body = await request.body()
        if len(body) > _MAX_BODY_BYTES:
            return _invalid_page()
        form = parse_qs(body.decode("utf-8", "replace"), keep_blank_values=True)
        pending_id = _field(form, "req")
        csrf = _field(form, "csrf")
        action = _field(form, "action")
        if not pending_id:
            return _invalid_page()

        # Concept: CSRF check first. A forged cross-site POST has no valid token, so it is
        # refused before it can touch the passphrase or the lockout counter.
        if not hmac.compare_digest(csrf.encode("utf-8"), csrf_token(pending_id).encode("utf-8")):
            return _html_response(_shell("<p>Your session expired. Reload and try again.</p>"), 403)

        info = provider.get_pending(pending_id)
        if info is None:
            return _invalid_page()

        if action == "deny":
            # Concept: denying needs no passphrase. Refusing access is always safe to do.
            try:
                redirect = await provider.deny(pending_id)
            except KeyError:
                return _invalid_page()
            return RedirectResponse(redirect, status_code=303, headers=SECURITY_HEADERS)

        if action != "approve":
            return _invalid_page()

        key = client_key(request)
        remaining = lock_remaining(key)
        if remaining is not None:
            # Concept: check the lockout BEFORE the passphrase. While locked, even the right
            # passphrase is not examined, so the lockout cannot be bypassed by guessing harder.
            retry_after = str(math.ceil(remaining))
            locked = _shell("<p>Too many wrong passphrase attempts. Try again later.</p>")
            return HTMLResponse(
                locked, status_code=429, headers={**SECURITY_HEADERS, "Retry-After": retry_after}
            )

        passphrase = _field(form, "passphrase")
        if not verify_passphrase(passphrase, passphrase_hash):
            # Concept: never log or echo the passphrase. The message is deliberately generic.
            record_failure(key)
            page = _consent_page(info, pending_id, csrf_token(pending_id), "Wrong passphrase.")
            return _html_response(page, status=401)

        failures.pop(key, None)
        try:
            redirect = await provider.approve(pending_id)
        except KeyError:
            return _invalid_page()
        return RedirectResponse(redirect, status_code=303, headers=SECURITY_HEADERS)

    return [
        Route("/consent", get_consent, methods=["GET"]),
        Route("/consent", post_consent, methods=["POST"]),
    ]
