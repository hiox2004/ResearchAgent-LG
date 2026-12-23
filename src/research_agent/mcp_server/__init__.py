"""MCP edge: lets an AI client (Claude Code, Claude Desktop) search the corpus as tools.

What: a Model Context Protocol server with two read-only tools, `search_papers` and
`list_corpus`. Why: the MCP server is the second thin edge over the shared ResearchService
(the first is the HTTP API). A client that speaks MCP gets the same verified evidence the
evals measured, with no second copy of the retrieval logic to keep in sync.
How it fits: server.py builds the FastMCP app; scripts/serve_mcp.py runs it over stdio.
"""

from research_agent.mcp_server.server import create_server

__all__ = ["create_server"]
