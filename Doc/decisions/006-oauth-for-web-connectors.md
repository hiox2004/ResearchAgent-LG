# ADR 006: OAuth for web connectors (claude.ai custom connector)

## Status

Accepted, 2026-12-23. Implemented and tested locally (9-step smoke flow passes against a live server); not yet tested against claude.ai.

## Context

ADR 004 and Doc/MCP.md describe two ways to reach the MCP server: stdio, for clients that start
the server on the same machine, and HTTP with a static bearer token, for clients that connect to a
URL through a tunnel. The static token is a real secret and the server refuses to start without
one, but it is not OAuth.

Believed, not verified against claude.ai: the claude.ai custom connector form expects OAuth, or no
authentication at all, and it has no field for an arbitrary bearer token. If that is right, the
token mode can be tested locally with curl but cannot be used from claude.ai. The web connector
therefore needs an OAuth 2.1 authorization server. The rest of this ADR records how it is built.

## Decision

**Embedded, single-owner authorization server.** The MCP server issues its own tokens. It does not
delegate sign-in to anyone else. The owner is the only user, so there are no accounts, no user
table, and no sign-up flow.

- **SDK routes.** The authorization endpoints come from the MCP Python SDK's auth routes
  (`mcp.server.auth.routes`): `/.well-known/oauth-authorization-server`, `/authorize`, `/token`,
  `/register` and `/revoke`. The protected-resource metadata is at
  `/.well-known/oauth-protected-resource/mcp`. A request to `/mcp` without a valid token gets 401
  with a `WWW-Authenticate` header that points to that metadata, which is how a client finds the
  server's authorization server.
- **Dynamic client registration (RFC 7591).** The connector registers itself at `/register`. The
  owner does not paste a client id or secret into claude.ai.
- **PKCE with S256 (RFC 7636).** Every authorization code is bound to a challenge. The SDK checks
  the verifier at `/token`, so a stolen code is useless on its own.
- **Consent by owner passphrase.** `/authorize` redirects to a consent page (`/consent`). The page
  shows the client name and the redirect host, and asks for the owner passphrase. Approval needs
  the passphrase, a CSRF token and the pending request id. The passphrase is stored as a scrypt
  hash in `MCP_OAUTH_PASSPHRASE_HASH`, never in plain text.
- **Tokens hashed at rest.** Authorization codes, access tokens and refresh tokens are stored in
  SQLite (`data/oauth.db`) as hashes. A copy of the database does not reveal a usable token.
- **Short-lived access tokens and rotating refresh tokens.** Access tokens expire quickly. Each
  refresh returns a new refresh token, and the old one stops working.
- **Refresh-token reuse is treated as theft.** Every token pair belongs to a *family*: the first
  pair from an authorization code starts it, and each rotation joins it (`family_id` column on
  both token tables). A rotated refresh token is kept and marked `used`, not deleted. If a used
  token is presented again, the server deletes every access and refresh token of that family for
  that client, then refuses the request with `invalid_grant`. The legitimate client, and the thief,
  must both authorize again. Reuse is detected in two places: when the token is loaded, and when it
  is exchanged (for two requests that race on the same token). The check runs only for the same
  client, so another client cannot use a stolen token to revoke someone else's family. Other
  families are not touched. An existing `data/oauth.db` is migrated on start: the missing columns
  are added, and each existing token pair becomes its own family. The migration is safe to repeat.
- **Lockout is keyed on a client address, optionally from a trusted proxy header.** The default
  key is the socket address, and forwarded headers are ignored, so a caller cannot dodge the
  lockout by sending a new header on each try. Behind a tunnel, every request may share the proxy's
  address, so the owner can opt in with `--trusted-proxy-header X-Forwarded-For` (or the
  `trusted_proxy_header` argument). The key is then the first value of that header. If the header
  is absent or empty, the socket address is used. The opt-in is safe only if the proxy overwrites
  the header with the address it saw. If the proxy appends to a header that a caller sent, the
  first value is the caller's own, and the caller can rotate it to get a fresh lockout bucket.

The implementation is split across `oauth_provider.py` (the SQLite store, registration, PKCE
checks, rotation) and `consent.py` (the consent page, CSRF, lockout). `scripts/serve_mcp.py` wires
them in with `--auth oauth --issuer-url https://<host>`. The end-to-end check is
`scripts/oauth_smoke.py`.

## Threat model

- **Public URL.** The tunnel makes the server reachable from the internet. Anyone can reach
  `/register`, `/authorize` and `/consent`.
- **Malicious client registration.** An attacker can register a client with a misleading name,
  for example one that imitates claude.ai. Mitigations: the consent page shows the redirect host
  so the owner can see where the code would go. All client-supplied text is escaped before it is
  shown. Approval needs the passphrase. Wrong passphrases lock out further attempts.
- **Passphrase guessing.** A lockout counter limits guesses per client address (the socket
  address, or the trusted proxy header when the owner has enabled it). Passphrase verification uses
  scrypt, which is slow for an attacker, and a constant-time comparison.
- **Token theft.** A stolen access token works only until it expires. Revocation (deleting
  `data/oauth.db`, or the revoke endpoint) cuts off all tokens at once. A replayed refresh token
  is refused, and its whole family is revoked, so a thief's copies of the family die with it.
- **Code interception.** PKCE stops a code from being redeemed without the verifier. Codes are
  single-use and short-lived.
- **Denial of service: not addressed.** Anyone who can reach the URL can send many requests. The
  lockout covers guessing, not load. A tunnel stopped when the owner is away is the only real
  control today.

## Alternatives rejected

- **A third-party identity provider (Auth0, Cloudflare Access, a hosted OIDC service).** It adds an
  account and a runtime dependency for a single-user server, and it moves the trust boundary to a
  service this project does not control. It would also need its own configuration in the connector
  flow. Rejected for now; it stays an option if more than one person ever needs access.
- **Static bearer token only.** Already built (`--transport http` with `MCP_AUTH_TOKEN`). It is not
  accepted by a connector form that expects OAuth, so it cannot serve the claude.ai use case.
- **No authentication.** Anyone with the URL could run searches and use the owner's CPU and notes.
  The notes tools (`save_note`, `recall_notes`) make this unacceptable.

## Limits

- **Single user.** There is one owner and one passphrase. There are no per-user scopes.
- **In-memory lockout resets on restart.** The failed-attempt counter lives in process memory, so a
  restart clears it. This is accepted for a single-owner server that is started by hand.
- **No TLS in this code.** The tunnel provides HTTPS. The issuer URL must be `https://` for any
  remote use. The SDK only allows plain HTTP for localhost, which is for local tests.
- **Not tested against claude.ai.** The smoke script drives the full flow over HTTP, but it is a
  client written for this project, not claude.ai. Whether claude.ai accepts the metadata, the
  registration response and the token format is unverified.
- **Not built yet:** the revoke endpoint's behaviour under load, token cleanup of expired rows, and
  any rate limit beyond the passphrase lockout.

## Consequences

- The connector can be added without pasting secrets into claude.ai, and the owner stays in
  control through one passphrase and the consent page.
- The server now has a small identity layer to keep correct. The smoke test is the guard for it:
  run it after any change to the auth code.
- The static bearer mode stays for local tools and scripts that send a header.

## Further limits found while building

- **The lockout counter is in memory.** It resets on restart. The trusted-header opt-in depends on
  the proxy overwriting that header, which the server cannot check.
- **Refresh tokens slide:** each rotation grants a fresh 30-day lifetime, so an active client never has to log in again unless revoked.
- **The static token, if set, never expires.**
- **SQLite calls are synchronous inside async handlers.** Fine for one owner; not for load.
