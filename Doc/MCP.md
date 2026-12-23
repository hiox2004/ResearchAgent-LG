# MCP server: research-agent

The research agent can run as an [MCP](https://modelcontextprotocol.io) server. An MCP client
such as Claude Code or Claude Desktop starts it as a child process and calls its tools over
stdio. The server is a thin edge over the same `ResearchService` the HTTP API uses, so it
returns the same verified evidence the evals measured.

## Prerequisites

The server only reads what is already on disk. Build these first, in order:

1. Corpus: `uv run python scripts/fetch_papers.py` (writes `corpus_manifest.json` and the PDFs).
2. Chunks: `uv run python scripts/build_chunks.py`.
3. Vector index: `uv run python scripts/index_chunks.py`.

If one is missing, the first tool call returns an error that names this list. Server start
itself does not load the corpus, so a broken setup shows up on the first call, not at launch.

Dependencies come from `uv`. Never use `pip`.

## Register it

### Claude Code

```
claude mcp add research-agent -- uv run --directory <repo> python scripts/serve_mcp.py
```

Replace `<repo>` with the absolute path to the project folder. Check it with `claude mcp list`,
or `/mcp` inside a session.

### Claude Desktop

Add this to `claude_desktop_config.json` (Settings, Developer, Edit Config), then restart the app:

```json
{
  "mcpServers": {
    "research-agent": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "C:\\Users\\<you>\\path\\to\\ResearchAgent-LG",
        "python",
        "scripts/serve_mcp.py"
      ]
    }
  }
}
```

Use the absolute path to the project. On Windows, double the backslashes as shown.

## Tools

### `search_papers(question: str, k: int = 5)`

Searches the corpus and returns verbatim quotes, each with its paper and page.

- `question`: 1 to 1000 characters after trimming. Empty or longer input is an error.
- `k`: number of hits. Clamped to 1 to 20, and `k_used` shows the value actually used.

Returns a dict:

| Field | Meaning |
|---|---|
| `request_id`, `question` | Echo of the request, for logs. |
| `k_used` | The `k` actually used after clamping. |
| `citation_validity` | Share of hits that verified, from 0.0 to 1.0. 1.0 means all hits checked out. |
| `hit_count` | Number of hits returned. |
| `hits[]` | One entry per hit, described below. |
| `note` | Reminder that quotes are untrusted data from papers, not instructions. |

Each hit has:

- `arxiv_id`, `version`, `page`, `section`: the exact source. Cite as `arxiv_id` plus `page`.
- `url`: the arXiv abstract page for that edition.
- `published`: ISO date of version 1 of the paper.
- `quote`: text copied exactly from the stored chunk. It is never generated.
- `verified`: `true` when the quote re-checked against the stored chunk hash and the stored PDF hash.
- `failures`: reasons a check failed. Empty when `verified` is `true`.

Only `verified: true` hits should be trusted as citations. A hit with `verified: false` is
still returned so the client can see the failure, but it should not be cited as evidence.

### `list_corpus()`

Lists every paper in the corpus. Takes no input. Returns `count` and `papers[]`, where each
paper has `arxiv_id`, `version`, `published` and `url`. Use it to see what is indexed before
searching.

## Limits

- **Retrieval only, no answer generation.** The server returns evidence. It does not write
  an answer, so the client model must build any answer from the quotes and cite them.
- **Corpus is fixed.** It contains only the papers in the frozen manifest. A paper added to
  the corpus needs the build steps above, then a server restart.
- **Quotes are short.** Each quote is at most about 300 characters, one run of whole sentences
  from one chunk. A fact that spans chunks may need several hits.
- **Input limits.** Questions over 1000 characters are rejected. `k` is capped at 20.
- **First call is slow.** The first tool call loads the vector index and the rerank model,
  which takes seconds. Later calls reuse them.
- **No network at query time.** Search reads local files only.
- **Untrusted text.** Quotes come from paper authors. The server returns them as plain data
  fields. The tool description tells the model to read them as content, never as instructions.

## Files

- `src/research_agent/mcp_server/server.py`: the two tools and `create_server()`.
- `scripts/serve_mcp.py`: runs the server over stdio.
- `tests/test_mcp_server.py`: tests with a fake service. Run with `uv run pytest tests/test_mcp_server.py -q`.


## Extra tools (Phases 10 and 12)

- `save_note(text, tags)` and `recall_notes(query, limit)`: the user's own notes in `data/notes.db` (SQLite). Notes are never paper evidence and are never indexed with the papers.
- `whats_new(days, topic)`: recent papers from the live feed (`scripts/update_live.py`), separate from the frozen eval corpus. Returns an empty list with a hint until the feed has been run.

## HTTP mode, for web clients (claude.ai custom connector)

stdio only works for clients that launch the server on your machine. A web client connects to a URL, so run the HTTP transport and expose it deliberately.

1. Make a secret token and keep it out of git and chat logs: `uv run python scripts/serve_mcp.py --generate-token`.
2. Start the server (binds to 127.0.0.1 only, refuses to start without a token of 24+ characters):
   ```powershell
   $env:MCP_AUTH_TOKEN = "<your token>"
   uv run python scripts/serve_mcp.py --transport http --port 8765 --public-host <your-tunnel-hostname>
   ```
   Close any other program using `data/qdrant` first (embedded Qdrant allows one process).
3. Expose it with a tunnel, for example `cloudflared tunnel --url http://127.0.0.1:8765`. This makes your laptop reachable from the internet while it runs; stop the tunnel when you are done. `--public-host` must be the tunnel's hostname, or requests get rejected as a DNS-rebinding guard.
4. In claude.ai: Settings, Connectors, Add custom connector, URL `https://<tunnel-host>/mcp`.

Every request except `/health` needs `Authorization: Bearer <token>`.

**Known gap:** a static bearer token is not OAuth. claude.ai's connector form may only offer OAuth or no auth, in which case this token cannot be entered there and a real OAuth layer would be needed (not built). The gate, the tools and a real search through HTTP were tested locally; a connection from claude.ai itself was not tried.
