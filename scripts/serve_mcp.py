"""Run the research-agent MCP server over stdio.

What: starts the FastMCP app from research_agent.mcp_server, speaking MCP on stdin/stdout.
Why: MCP clients (Claude Code, Claude Desktop) start this script as a child process and
talk to it over those pipes. Nothing else should print to stdout here, because stdout is
the protocol channel.
How to run: `uv run python scripts/serve_mcp.py`. See Doc/MCP.md for registering it.
"""

from research_agent.mcp_server.server import create_server


def main() -> None:
    # Concept: stdio transport. The client launches this process, writes JSON-RPC requests to
    # stdin and reads responses from stdout. The service is built on the first tool call.
    create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
