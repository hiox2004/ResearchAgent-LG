"""Run the research agent's HTTP API with uvicorn.

What: parses --host and --port, configures logging, and starts the FastAPI app from
research_agent.api.app.create_app().

Why: one command starts a local server that a browser, curl or another service can call.
Binding to 127.0.0.1 by default means only this machine can reach it. Pass --host 0.0.0.0
only when you deliberately want other machines on the network to connect.

How it fits: this is the entry point for the HTTP edge, next to the MCP server planned for
Phase 9. Both call the same ResearchService, so they return the same evidence.

Usage:  uv run python scripts/serve_api.py --port 8000
        then open http://127.0.0.1:8000/docs
"""

import argparse

import uvicorn

from research_agent.api.app import create_app
from research_agent.observability.logs import setup_logging


def main(argv: list[str] | None = None) -> None:
    # Concept: argparse reads command-line flags. default= is used when a flag is missing, and
    # type=int converts the text "8000" into a number, so the port is checked at parse time.
    parser = argparse.ArgumentParser(description="Serve the research agent HTTP API.")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="interface to listen on (default 127.0.0.1: this machine only)",
    )
    parser.add_argument("--port", type=int, default=8000, help="TCP port (default 8000)")
    args = parser.parse_args(argv)

    # Concept: setup_logging() must run once, at process start, before the first request, so
    # every log line uses the same JSON or console format.
    setup_logging()

    # Concept: uvicorn is the ASGI server that runs the app. It handles the network connections
    # and passes each HTTP request to the FastAPI app. The service is built lazily on the first
    # search, so startup stays fast even though the index is large.
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
