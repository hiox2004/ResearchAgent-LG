"""Run the research-agent MCP server over stdio (default) or token-protected HTTP.

What: starts the FastMCP app from research_agent.mcp_server.
Why: stdio is for clients that launch this script themselves (Claude Code, Claude Desktop);
nothing else may print to stdout there, because stdout is the protocol channel. HTTP is for
clients that connect to a URL (for example a claude.ai custom connector through a tunnel).
How to run:
    uv run python scripts/serve_mcp.py                          # stdio
    uv run python scripts/serve_mcp.py --generate-token         # print a strong random token
    MCP_AUTH_TOKEN=... uv run python scripts/serve_mcp.py --transport http \
        --public-host my-tunnel.example.com                     # HTTP on 127.0.0.1:8765
HTTP binds to 127.0.0.1 only. Exposing it to the internet (a tunnel) is a separate, deliberate
step; see Doc/MCP.md. Embedded Qdrant allows one process, so stop other users of data/qdrant.
"""

import argparse
import os
import secrets

from mcp.server.transport_security import TransportSecuritySettings

from research_agent.mcp_server.http import WeakTokenError, build_http_app
from research_agent.mcp_server.server import create_server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--public-host",
        action="append",
        default=[],
        help="extra Host header value to accept (your tunnel hostname); repeatable",
    )
    parser.add_argument("--generate-token", action="store_true")
    parser.add_argument("--auth", choices=["token", "oauth"], default="token")
    parser.add_argument(
        "--issuer-url", help="public https URL of this server (OAuth mode), e.g. your tunnel"
    )
    parser.add_argument(
        "--trusted-proxy-header",
        default=None,
        help=(
            "OAuth mode only: key the consent lockout on the first value of this header "
            '(e.g. "X-Forwarded-For") instead of the socket IP. Set it only when your '
            "tunnel or proxy overwrites the header. Default: socket IP."
        ),
    )
    parser.add_argument("--hash-passphrase", action="store_true")
    args = parser.parse_args()

    if args.hash_passphrase:
        _print_passphrase_hash()
        return

    if args.generate_token:
        print(secrets.token_urlsafe(32))
        return

    if args.transport == "stdio":
        # Concept: stdio transport. The client launches this process and talks over its pipes.
        create_server().run(transport="stdio")
        return

    # Concept: DNS-rebinding protection. A browser could be tricked into calling a local server
    # under an attacker's hostname. FastMCP rejects Host headers not on this list.
    allowed = ["127.0.0.1:*", "localhost:*", *args.public_host]
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True, allowed_hosts=allowed
    )
    if args.auth == "oauth":
        _run_oauth(args, security)
        return
    mcp = create_server(transport_security=security)
    try:
        app = build_http_app(mcp.streamable_http_app(), os.environ.get("MCP_AUTH_TOKEN"))
    except WeakTokenError as exc:
        raise SystemExit(str(exc)) from exc

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def _print_passphrase_hash() -> None:
    """Prompt twice (hidden) and print the scrypt hash to put in MCP_OAUTH_PASSPHRASE_HASH."""
    import getpass

    from research_agent.mcp_server.consent import hash_passphrase

    first = getpass.getpass("Owner passphrase (12+ characters): ")
    if first != getpass.getpass("Repeat it: "):
        raise SystemExit("Passphrases differ.")
    try:
        print(hash_passphrase(first))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _run_oauth(args: argparse.Namespace, security: TransportSecuritySettings) -> None:
    """Serve MCP with the embedded OAuth 2.1 authorization server (ADR 006)."""
    import uvicorn
    from mcp.server.auth.settings import (
        AuthSettings,
        ClientRegistrationOptions,
        RevocationOptions,
    )
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from research_agent.config import settings
    from research_agent.mcp_server.consent import make_consent_routes
    from research_agent.mcp_server.oauth_provider import OwnerOAuthProvider

    issuer = (args.issuer_url or "").rstrip("/")
    local = issuer.startswith(("http://127.0.0.1", "http://localhost"))
    if not issuer or not (issuer.startswith("https://") or local):
        raise SystemExit("--issuer-url must be the public https URL (http only for localhost).")
    passphrase_hash = os.environ.get("MCP_OAUTH_PASSPHRASE_HASH", "")
    if not passphrase_hash.startswith("scrypt$"):
        raise SystemExit(
            "Set MCP_OAUTH_PASSPHRASE_HASH (make one with --hash-passphrase) before starting."
        )

    # Concept: an optional static token is still accepted as a valid access token, so scripts and
    # Claude Code can keep using a plain bearer token while web clients use OAuth.
    provider = OwnerOAuthProvider(
        settings.data_dir / "oauth.db", issuer, static_token=os.environ.get("MCP_AUTH_TOKEN")
    )

    async def health(_request: object) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    auth = AuthSettings(
        issuer_url=issuer,  # type: ignore[arg-type]
        resource_server_url=f"{issuer}/mcp",  # type: ignore[arg-type]
        client_registration_options=ClientRegistrationOptions(
            enabled=True, valid_scopes=["mcp"], default_scopes=["mcp"]
        ),
        revocation_options=RevocationOptions(enabled=True),
        required_scopes=["mcp"],
        validate_token_resource=False,
    )
    mcp = create_server(
        transport_security=security,
        auth_settings=auth,
        auth_provider=provider,
        extra_routes=[
            *make_consent_routes(
                provider, passphrase_hash, trusted_proxy_header=args.trusted_proxy_header
            ),
            Route("/health", health, methods=["GET"]),
        ],
    )
    uvicorn.run(mcp.streamable_http_app(), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
