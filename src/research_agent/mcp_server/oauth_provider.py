"""A single-owner OAuth 2.1 authorization server for the MCP HTTP transport, kept in SQLite.

What: OwnerOAuthProvider implements the MCP SDK's OAuthAuthorizationServerProvider protocol.
It registers clients (RFC 7591), sends the browser to a consent page, issues short-lived
authorization codes (PKCE is checked by the SDK), and hands out rotating refresh tokens.

Why: claude.ai connectors speak OAuth, not a static bearer token. The owner must approve each
client once, on a page only the owner can reach, and no token is ever issued without that.

How it fits: `authorize()` returns a URL to `/consent?req=...`. The consent page (another
module) calls `get_pending`, then `approve` or `deny`, and redirects the browser back to the
client. The SDK's token and authorize handlers call the other methods.

Security notes (honest):
- Codes, access tokens, refresh tokens and pending-request ids are stored only as SHA-256
  hashes. A leaked database file does not contain a usable token.
- Anyone can call dynamic registration, but a registered client gets nothing until the owner
  approves it on the consent page. The consent page must not be publicly reachable without
  the owner's own login, or this boundary is gone.
- Refresh tokens rotate. A used refresh token is kept, marked used, so that a replay is
  recognised. Replaying one revokes the whole token family (every access and refresh token that
  descends from the same authorization, for that client) and is refused. See ADR 006.
- The static token (optional) is a single shared secret and never expires. It is compared in
  constant time, but it is only as strong as its length and secrecy.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    OAuthAuthorizationServerProvider,
    RefreshToken,
    RegistrationError,
    TokenError,
    construct_redirect_uri,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

CODE_TTL_SECONDS = 300  # RFC 6749 §4.1.2 recommends a code lasts at most a few minutes
ACCESS_TTL_SECONDS = 3600
REFRESH_TTL_SECONDS = 30 * 24 * 3600
PENDING_TTL_SECONDS = 600  # how long the owner has to answer the consent page
DEFAULT_SCOPES = ["mcp"]
OWNER_SUBJECT = "owner"  # there is only one resource owner, so the subject is a constant
STATIC_CLIENT_ID = "static-token"
STATIC_EXPIRES_AT = 4102444800  # 2100-01-01 UTC: effectively never
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1"})
SECRET_BYTES = 32  # 256 random bits; the SDK asks for at least 160

_SCHEMA = """
CREATE TABLE IF NOT EXISTS clients (
    client_id TEXT PRIMARY KEY,
    json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pending (
    pending_hash TEXT PRIMARY KEY,
    client_id TEXT NOT NULL,
    params TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS codes (
    code_hash TEXT PRIMARY KEY,
    client_id TEXT NOT NULL,
    data TEXT NOT NULL,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS access_tokens (
    token_hash TEXT PRIMARY KEY,
    pair_id TEXT NOT NULL,
    client_id TEXT NOT NULL,
    data TEXT NOT NULL,
    expires_at REAL NOT NULL,
    family_id TEXT
);
CREATE TABLE IF NOT EXISTS refresh_tokens (
    token_hash TEXT PRIMARY KEY,
    pair_id TEXT NOT NULL,
    client_id TEXT NOT NULL,
    data TEXT NOT NULL,
    expires_at REAL NOT NULL,
    family_id TEXT,
    used INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS access_tokens_pair ON access_tokens (pair_id);
CREATE INDEX IF NOT EXISTS refresh_tokens_pair ON refresh_tokens (pair_id);
"""

# Concept: columns added after the first release. CREATE TABLE IF NOT EXISTS does nothing to a
# table that already exists, so an existing data/oauth.db needs these added by ALTER TABLE.
# Each entry is (table, column, declaration). Only columns that are missing get added.
_ADDED_COLUMNS = (
    ("access_tokens", "family_id", "TEXT"),
    ("refresh_tokens", "family_id", "TEXT"),
    ("refresh_tokens", "used", "INTEGER NOT NULL DEFAULT 0"),
)
# Created after the migration, because the family_id column may not exist until then.
_FAMILY_INDEXES = """
CREATE INDEX IF NOT EXISTS access_tokens_family ON access_tokens (family_id);
CREATE INDEX IF NOT EXISTS refresh_tokens_family ON refresh_tokens (family_id);
"""


@dataclass(frozen=True)
class PendingAuth:
    """What the consent page shows the owner about one waiting authorization request."""

    pending_id: str
    client_name: str
    redirect_host: str
    scopes: list[str]


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _new_secret() -> str:
    # Concept: secrets draws from the OS random source. Tokens must be unguessable, so never
    # use random.random() or a timestamp for them.
    return secrets.token_urlsafe(SECRET_BYTES)


def _is_allowed_redirect(uri: str) -> bool:
    # Concept: an authorization code is sent to the redirect URI, so a plain-http URI would
    # leak it on the network. We allow https anywhere, and http only on the loopback address,
    # which never leaves the machine. Native apps and local tools need the loopback case.
    parts = urlparse(uri)
    if parts.scheme == "https":
        return bool(parts.hostname)
    return parts.scheme == "http" and parts.hostname in LOOPBACK_HOSTS


def _scopes_of(params: AuthorizationParams) -> list[str]:
    return list(params.scopes) if params.scopes else list(DEFAULT_SCOPES)


# Concept: a transaction groups several statements so they succeed or fail together.
# BEGIN IMMEDIATE takes the write lock up front, so two requests cannot both spend one code.
class _Transaction:
    # Concept: this is a plain class, not @contextmanager, on purpose. contextlib tries to set
    # __traceback__ on an exception that passes through it, and the SDK's TokenError and
    # RegistrationError are frozen dataclasses, so that assignment would crash. A class's
    # __exit__ does not touch the exception, so TokenError reaches the caller unchanged.
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def __enter__(self) -> sqlite3.Connection:
        self.conn.execute("BEGIN IMMEDIATE")
        return self.conn

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        # Returning None (not True) means the exception is never swallowed.
        self.conn.execute("ROLLBACK" if exc_type is not None else "COMMIT")


class OwnerOAuthProvider:
    """OAuth provider for one owner. Each call opens its own SQLite connection.

    Concept: WAL (write-ahead logging) lets readers run while a writer works, so the
    server can answer a token request while the consent page is writing a code. A new
    connection per call means no connection is shared between threads.
    """

    def __init__(
        self, db_path: Path | str, issuer_url: str, static_token: str | None = None
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.issuer_url = issuer_url.rstrip("/")
        self.static_token = static_token
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(_SCHEMA)
            _migrate(conn)
            conn.executescript(_FAMILY_INDEXES)

    def _connect(self) -> sqlite3.Connection:
        # isolation_level=None: we open transactions ourselves with BEGIN IMMEDIATE.
        conn = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _purge(conn: sqlite3.Connection, now: float) -> None:
        # Concept: expired rows are ignored on read, and deleted lazily on the next write.
        # That keeps the file small without a background thread.
        conn.execute("DELETE FROM pending WHERE created_at <= ?", (now - PENDING_TTL_SECONDS,))
        conn.execute("DELETE FROM codes WHERE expires_at <= ?", (now,))
        conn.execute("DELETE FROM access_tokens WHERE expires_at <= ?", (now,))
        conn.execute("DELETE FROM refresh_tokens WHERE expires_at <= ?", (now,))

    # ---- clients -----------------------------------------------------------------------

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        with closing(self._connect()) as conn:
            return _load_client(conn, client_id)

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        """Store a client after checking its redirect URIs. Registration grants no tokens."""
        uris = client_info.redirect_uris or []
        if not uris:
            raise RegistrationError("invalid_redirect_uri", "at least one redirect_uri is required")
        for uri in uris:
            if not _is_allowed_redirect(str(uri)):
                raise RegistrationError(
                    "invalid_redirect_uri",
                    f"redirect_uri {uri} must use https, or http on localhost or 127.0.0.1",
                )
        if client_info.client_id is None:
            client_info = client_info.model_copy(update={"client_id": secrets.token_urlsafe(16)})
        with closing(self._connect()) as conn, _Transaction(conn):
            conn.execute(
                "INSERT OR REPLACE INTO clients (client_id, json) VALUES (?, ?)",
                (client_info.client_id, client_info.model_dump_json()),
            )

    # ---- authorization (consent) ---------------------------------------------------------

    async def authorize(
        self, client: OAuthClientInformationFull, params: AuthorizationParams
    ) -> str:
        """Park the request and return the consent URL. No code is issued yet."""
        if client.client_id is None:
            raise RegistrationError("invalid_client_metadata", "client has no client_id")
        pending_id = _new_secret()
        now = time.time()
        with closing(self._connect()) as conn, _Transaction(conn):
            self._purge(conn, now)
            # Concept: the pending id is in the consent URL, so it works like a password for
            # one approval. We store only its hash, the same as the tokens.
            conn.execute(
                "INSERT INTO pending (pending_hash, client_id, params, created_at) "
                "VALUES (?, ?, ?, ?)",
                (_sha256(pending_id), client.client_id, params.model_dump_json(), now),
            )
        return f"{self.issuer_url}/consent?req={pending_id}"

    def get_pending(self, pending_id: str) -> PendingAuth | None:
        """Describe a waiting request for the consent page. None if missing or expired."""
        now = time.time()
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT client_id, params FROM pending WHERE pending_hash = ? AND created_at > ?",
                (_sha256(pending_id), now - PENDING_TTL_SECONDS),
            ).fetchone()
            if row is None:
                return None
            params = AuthorizationParams.model_validate_json(row["params"])
            client = _load_client(conn, row["client_id"])
        client_name = client.client_name if client and client.client_name else row["client_id"]
        return PendingAuth(
            pending_id=pending_id,
            client_name=client_name,
            redirect_host=urlparse(str(params.redirect_uri)).hostname or "",
            scopes=_scopes_of(params),
        )

    async def approve(self, pending_id: str) -> str:
        """Owner says yes: mint a one-time code and return the URL to send the browser to."""
        now = time.time()
        with closing(self._connect()) as conn, _Transaction(conn):
            self._purge(conn, now)
            row = _take_pending(conn, pending_id, now)
            if row is None:
                raise KeyError(pending_id)
            params = AuthorizationParams.model_validate_json(row["params"])
            code = _new_secret()
            auth_code = AuthorizationCode(
                code=code,
                scopes=_scopes_of(params),
                expires_at=now + CODE_TTL_SECONDS,
                client_id=row["client_id"],
                code_challenge=params.code_challenge,
                redirect_uri=params.redirect_uri,
                redirect_uri_provided_explicitly=params.redirect_uri_provided_explicitly,
                resource=params.resource,
                subject=OWNER_SUBJECT,
            )
            conn.execute(
                "INSERT INTO codes (code_hash, client_id, data, expires_at) VALUES (?, ?, ?, ?)",
                (
                    _sha256(code),
                    row["client_id"],
                    auth_code.model_dump_json(exclude={"code"}),
                    auth_code.expires_at,
                ),
            )
        return construct_redirect_uri(str(params.redirect_uri), code=code, state=params.state)

    async def deny(self, pending_id: str) -> str:
        """Owner says no: drop the request and return the client's error redirect."""
        now = time.time()
        with closing(self._connect()) as conn, _Transaction(conn):
            self._purge(conn, now)
            row = _take_pending(conn, pending_id, now)
            if row is None:
                raise KeyError(pending_id)
            params = AuthorizationParams.model_validate_json(row["params"])
        return construct_redirect_uri(
            str(params.redirect_uri), error="access_denied", state=params.state
        )

    # ---- authorization codes ---------------------------------------------------------------

    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> AuthorizationCode | None:
        now = time.time()
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT data FROM codes WHERE code_hash = ? AND expires_at > ?",
                (_sha256(authorization_code), now),
            ).fetchone()
        if row is None:
            return None
        return AuthorizationCode(code=authorization_code, **json.loads(row["data"]))

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode
    ) -> OAuthToken:
        now = time.time()
        with closing(self._connect()) as conn, _Transaction(conn):
            self._purge(conn, now)
            # Concept: delete-then-check is the single-use guard. Two requests that race on
            # the same code cannot both succeed: only one DELETE finds the row.
            cur = conn.execute(
                "DELETE FROM codes WHERE code_hash = ? AND client_id = ? AND expires_at > ?",
                (_sha256(authorization_code.code), authorization_code.client_id, now),
            )
            if cur.rowcount == 0:
                raise TokenError(
                    "invalid_grant", "authorization code is unknown, expired, or already used"
                )
            return _issue_tokens(
                conn,
                client_id=authorization_code.client_id,
                scopes=authorization_code.scopes,
                resource=authorization_code.resource,
                subject=authorization_code.subject,
                now=now,
            )

    # ---- refresh tokens ----------------------------------------------------------------------

    async def load_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: str
    ) -> RefreshToken | None:
        now = time.time()
        with closing(self._connect()) as conn, _Transaction(conn):
            row = conn.execute(
                "SELECT client_id, family_id, used, data FROM refresh_tokens "
                "WHERE token_hash = ? AND expires_at > ?",
                (_sha256(refresh_token), now),
            ).fetchone()
            if row is None:
                return None
            if row["used"]:
                # Concept: reuse detection. A rotated refresh token was presented again, so
                # either the client or a thief still holds the old copy. We cannot tell which,
                # so the whole family is revoked. This returns None (no exception), so the
                # revocation is committed; raising here would roll it back.
                if row["client_id"] == client.client_id:
                    _revoke_family(conn, row["family_id"], row["client_id"])
                return None
        return RefreshToken(token=refresh_token, **json.loads(row["data"]))

    async def exchange_refresh_token(
        self,
        client: OAuthClientInformationFull,
        refresh_token: RefreshToken,
        scopes: list[str],
    ) -> OAuthToken:
        now = time.time()
        digest = _sha256(refresh_token.token)
        token: OAuthToken | None = None  # stays None only on the reuse path below
        with closing(self._connect()) as conn, _Transaction(conn):
            self._purge(conn, now)
            row = conn.execute(
                "SELECT pair_id, family_id, used FROM refresh_tokens "
                "WHERE token_hash = ? AND client_id = ? AND expires_at > ?",
                (digest, refresh_token.client_id, now),
            ).fetchone()
            if row is None:
                raise TokenError(
                    "invalid_grant", "refresh token is unknown, expired, or already used"
                )
            if row["used"]:
                # Concurrent replay: two requests presented the same token and this one lost
                # the race. Same response as reuse in load_refresh_token.
                _revoke_family(conn, row["family_id"], refresh_token.client_id)
            else:
                if not set(scopes) <= set(refresh_token.scopes):
                    raise TokenError(
                        "invalid_scope", "requested scope was not granted to this token"
                    )
                # Concept: rotation. The old refresh token is marked used (kept, so a replay can
                # be recognised), and its access token (same pair_id) is deleted. The new pair
                # joins the same family, so a later replay of the old token revokes all of it.
                conn.execute("UPDATE refresh_tokens SET used = 1 WHERE token_hash = ?", (digest,))
                conn.execute("DELETE FROM access_tokens WHERE pair_id = ?", (row["pair_id"],))
                token = _issue_tokens(
                    conn,
                    client_id=refresh_token.client_id,
                    scopes=scopes,
                    resource=refresh_token.resource,
                    subject=refresh_token.subject,
                    now=now,
                    family_id=row["family_id"],
                )
        if token is None:
            # Raised after the transaction has committed, so the family revocation is kept.
            raise TokenError(
                "invalid_grant", "refresh token was already used; all its tokens were revoked"
            )
        return token

    # ---- access tokens -----------------------------------------------------------------------

    async def load_access_token(self, token: str) -> AccessToken | None:
        if self.static_token is not None and hmac.compare_digest(
            token.encode(), self.static_token.encode()
        ):
            # Concept: compare_digest takes the same time whether the first byte or the last
            # byte differs, so a timing side channel cannot reveal the token one byte at a time.
            return AccessToken(
                token=token,
                client_id=STATIC_CLIENT_ID,
                scopes=list(DEFAULT_SCOPES),
                expires_at=STATIC_EXPIRES_AT,
                subject=OWNER_SUBJECT,
            )
        now = time.time()
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT data FROM access_tokens WHERE token_hash = ? AND expires_at > ?",
                (_sha256(token), now),
            ).fetchone()
        if row is None:
            return None
        return AccessToken(token=token, **json.loads(row["data"]))

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        """Remove a token and its partner (access and refresh share a pair_id). Unknown: no-op."""
        digest = _sha256(token.token)
        now = time.time()
        with closing(self._connect()) as conn, _Transaction(conn):
            self._purge(conn, now)
            row = conn.execute(
                "SELECT pair_id FROM access_tokens WHERE token_hash = ? "
                "UNION ALL SELECT pair_id FROM refresh_tokens WHERE token_hash = ?",
                (digest, digest),
            ).fetchone()
            if row is None:
                return
            conn.execute("DELETE FROM access_tokens WHERE pair_id = ?", (row["pair_id"],))
            conn.execute("DELETE FROM refresh_tokens WHERE pair_id = ?", (row["pair_id"],))


def _migrate(conn: sqlite3.Connection) -> None:
    """Add any column from _ADDED_COLUMNS that an older database file lacks. Safe to re-run.

    Concept: SQLite's ALTER TABLE ADD COLUMN is cheap and keeps existing rows. Each old token
    pair becomes its own family (family_id = pair_id). That is correct, because the old code
    deleted used refresh tokens, so no old pair has a rotation chain to join.
    """
    for table, column, declaration in _ADDED_COLUMNS:
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        if column in existing:
            continue
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")
        if column == "family_id":
            conn.execute(f"UPDATE {table} SET family_id = pair_id WHERE family_id IS NULL")


def _revoke_family(conn: sqlite3.Connection, family_id: str | None, client_id: str) -> None:
    """Delete every access and refresh token of one client's family, used or not."""
    # Concept: a family is the chain of tokens from one authorization: the first pair, then each
    # rotation. Revoking it cuts off a thief who replayed an old token, and the legitimate
    # client must authorize again. Only this client's tokens are touched.
    conn.execute(
        "DELETE FROM access_tokens WHERE family_id = ? AND client_id = ?", (family_id, client_id)
    )
    conn.execute(
        "DELETE FROM refresh_tokens WHERE family_id = ? AND client_id = ?", (family_id, client_id)
    )


def _load_client(conn: sqlite3.Connection, client_id: str) -> OAuthClientInformationFull | None:
    row = conn.execute("SELECT json FROM clients WHERE client_id = ?", (client_id,)).fetchone()
    if row is None:
        return None
    return OAuthClientInformationFull.model_validate_json(row["json"])


def _take_pending(conn: sqlite3.Connection, pending_id: str, now: float) -> sqlite3.Row | None:
    """Read a live pending row and delete it, so it can be answered only once."""
    digest = _sha256(pending_id)
    row = conn.execute(
        "SELECT client_id, params FROM pending WHERE pending_hash = ? AND created_at > ?",
        (digest, now - PENDING_TTL_SECONDS),
    ).fetchone()
    if row is None:
        return None
    conn.execute("DELETE FROM pending WHERE pending_hash = ?", (digest,))
    return row


def _issue_tokens(
    conn: sqlite3.Connection,
    *,
    client_id: str,
    scopes: list[str],
    resource: str | None,
    subject: str | None,
    now: float,
    family_id: str | None = None,
) -> OAuthToken:
    """Insert a new access and refresh token pair. Only their hashes reach the database.

    A first pair (from an authorization code) starts a new family, so family_id defaults to the
    new pair_id. A rotated pair passes the family_id of the token it replaces.
    """
    pair_id = _new_secret()
    if family_id is None:
        family_id = pair_id
    access = _new_secret()
    refresh = _new_secret()
    # Concept: expiry is stored as int(now) + TTL, so it is never later than now + TTL.
    access_model = AccessToken(
        token=access,
        client_id=client_id,
        scopes=scopes,
        expires_at=int(now) + ACCESS_TTL_SECONDS,
        resource=resource,
        subject=subject,
    )
    refresh_model = RefreshToken(
        token=refresh,
        client_id=client_id,
        scopes=scopes,
        expires_at=int(now) + REFRESH_TTL_SECONDS,
        resource=resource,
        subject=subject,
    )
    conn.execute(
        "INSERT INTO access_tokens (token_hash, pair_id, client_id, data, expires_at, family_id) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            _sha256(access),
            pair_id,
            client_id,
            access_model.model_dump_json(exclude={"token"}),
            float(access_model.expires_at or 0),
            family_id,
        ),
    )
    conn.execute(
        "INSERT INTO refresh_tokens "
        "(token_hash, pair_id, client_id, data, expires_at, family_id, used) "
        "VALUES (?, ?, ?, ?, ?, ?, 0)",
        (
            _sha256(refresh),
            pair_id,
            client_id,
            refresh_model.model_dump_json(exclude={"token"}),
            float(refresh_model.expires_at or 0),
            family_id,
        ),
    )
    return OAuthToken(
        access_token=access,
        token_type="Bearer",
        expires_in=ACCESS_TTL_SECONDS,
        refresh_token=refresh,
        scope=" ".join(scopes),
    )


def _as_sdk_provider(
    provider: OwnerOAuthProvider,
) -> OAuthAuthorizationServerProvider[AuthorizationCode, RefreshToken, AccessToken]:
    # Concept: this function does nothing at runtime. Pyright checks that OwnerOAuthProvider
    # really satisfies the SDK's Protocol, so a signature drift fails the type check here.
    return provider
