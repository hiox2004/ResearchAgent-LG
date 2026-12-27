"""Call one tool on a running research-agent MCP server from the command line.

What: `uv run python scripts/mcp_shim.py --config run.json search_papers '{"question": "..."}'`
sends one tools/call request to the server named in the config and prints the tool's JSON
result. Every call is appended to a log file with the tool name and the size of the answer.
Why: the research-harness experiment (Doc/RESEARCH.md, Doc/RESULTS.md 2f) runs cheap subagents
that can only use a shell. This gives them the same tools a chat client has, and the log gives
us the number of tool calls and the output size per run, which is how the two arms are compared.
How it fits: it is a client only. It uses plain httpx and the server's bearer token, no MCP
client library, so it is short enough to read in one go. It is an experiment tool, not part of
the product.

Config file (JSON): {"url": "http://127.0.0.1:8765", "token": "...", "log": "path/to/log.jsonl"}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def _parse(response: httpx.Response) -> dict:
    """A reply is plain JSON or a server-sent-event stream; both carry one JSON object."""
    text = response.text
    # Concept: server-sent events put the JSON after "data:" on a line of its own.
    lines = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
    return json.loads(lines[0] if lines else text)


def call_tool(config: dict, tool: str, arguments: dict) -> dict:
    """Open a session, call one tool, return its structured result (or an error dict)."""
    headers = {**_HEADERS, "Authorization": f"Bearer {config['token']}"}
    url = config["url"].rstrip("/") + "/mcp"
    with httpx.Client(timeout=240) as client:
        init = client.post(
            url,
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "shim", "version": "0"},
                },
            },
        )
        session = init.headers.get("mcp-session-id")
        headers = {**headers, **({"mcp-session-id": session} if session else {})}
        client.post(
            url, headers=headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"}
        )
        reply = _parse(
            client.post(
                url,
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": tool, "arguments": arguments},
                },
            )
        )
    result = reply.get("result", {})
    if result.get("isError"):
        return {"error": result["content"][0]["text"]}
    return result.get("structuredContent") or json.loads(result["content"][0]["text"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("tool")
    parser.add_argument("arguments", nargs="?", default="{}", help="JSON object")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    payload = call_tool(config, args.tool, json.loads(args.arguments))
    out = json.dumps(payload, ensure_ascii=False)
    # Concept: the log records SIZE only (characters), never the content, so it is cheap and
    # safe to keep. One line per call; the scorer sums them per run.
    with open(config["log"], "a", encoding="utf-8") as log:
        log.write(json.dumps({"tool": args.tool, "out_chars": len(out)}) + "\n")
    # Concept: Windows consoles default to a legacy code page; paper text has characters outside
    # it (ligatures, Greek letters). Writing UTF-8 bytes directly avoids a UnicodeEncodeError.
    sys.stdout.buffer.write((out + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
