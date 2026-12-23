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
    args = parser.parse_args()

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
    mcp = create_server(transport_security=security)
    try:
        app = build_http_app(mcp.streamable_http_app(), os.environ.get("MCP_AUTH_TOKEN"))
    except WeakTokenError as exc:
        raise SystemExit(str(exc)) from exc

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
