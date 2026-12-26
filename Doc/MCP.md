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

**Note:** a static bearer token is not OAuth. If claude.ai's connector form does not accept it, use the OAuth mode below (built). The gate, the tools and a real search through HTTP were tested locally; a connection from claude.ai itself was not tried.

## OAuth mode (claude.ai custom connector)

claude.ai's connector form expects OAuth, not a static token (believed, not verified against
claude.ai; see `Doc/decisions/006-oauth-for-web-connectors.md`). OAuth mode makes the server its
own authorization server, for a single owner. You approve each new client on a consent page with
your passphrase.

### One-time setup

1. Choose a passphrase and hash it. The command prompts for it and prints a scrypt string. Keep the
   plain passphrase in your password manager, not in a file:
   ```powershell
   uv run python scripts/serve_mcp.py --hash-passphrase
   ```
2. Set the hash and the public issuer URL. Use your tunnel's address, starting with `https://`:
   ```powershell
   $env:MCP_OAUTH_PASSPHRASE_HASH = "<the scrypt string from step 1>"
   $env:MCP_ISSUER_URL = "https://<tunnel-host>"
   ```

### Each session

3. Start the server in OAuth mode. It binds to 127.0.0.1 and must match the tunnel's host:
   ```powershell
   uv run python scripts/serve_mcp.py --transport http --auth oauth --issuer-url https://<tunnel-host> --public-host <tunnel-host>
   ```
   Close any other program using `data/qdrant` first (embedded Qdrant allows one process).
4. Start a tunnel to the same port, for example `cloudflared tunnel --url http://127.0.0.1:8765`.
   The tunnel makes your laptop reachable from the internet while it runs. Stop it when you are
   done. `--public-host` must be the tunnel's hostname, or requests are rejected by the
   DNS-rebinding guard.
5. In claude.ai: Settings, Connectors, Add custom connector. URL `https://<tunnel-host>/mcp`.
   Leave the OAuth client id and client secret fields **empty**. The server registers the client
   itself (dynamic registration).
6. claude.ai opens the consent page on your server. Check the redirect host shown on the page,
   type your passphrase and approve. The connector then lists the tools.

### Lockout behind a tunnel

Five wrong passphrases lock the consent page for 5 minutes, per client address. Behind a tunnel
every request may arrive from the same proxy address, so by default the lockout is keyed on the
socket address and forwarded headers are ignored. A caller cannot dodge the lockout by sending a
new header. If the lockout gets shared with real visitors, you can key it on the forwarded client
address instead:

```powershell
uv run python scripts/serve_mcp.py --transport http --auth oauth --issuer-url https://<tunnel-host> --public-host <tunnel-host> --trusted-proxy-header X-Forwarded-For
```

Turn this on only if your tunnel or proxy **overwrites** `X-Forwarded-For` with the address it saw.
The server uses the first value of the header. If the proxy appends to a header a caller sent, a
caller can forge that first value and get a fresh lockout bucket for each try. When the header is
absent or empty, the socket address is used.

### Refresh-token reuse

Refresh tokens rotate: each refresh returns a new refresh token and the old one stops working. If an
old one is presented again, the server treats it as stolen. It deletes every access and refresh token
from that authorization for that client, and refuses the request. Claude then has to be authorized
again through the consent page. Tokens from other authorizations are not affected. An existing
`data/oauth.db` is upgraded in place on start, so no reset is needed.

### Check it works

With the server running, and the same passphrase available:

```powershell
$env:OAUTH_SMOKE_PASSPHRASE = "<your passphrase>"
uv run python scripts/oauth_smoke.py --base-url https://<tunnel-host>
```

It runs the whole flow over HTTP: discovery, a 401 without a token, client registration, PKCE,
consent, token, an MCP call, refresh rotation, and two refusals. It prints PASS or FAIL per step
and exits with 1 if any step fails. Use the issuer URL as `--base-url`, the same value as
`MCP_ISSUER_URL`.

### Revoke access

- To cut off every client and every token at once, stop the server and delete `data/oauth.db`.
  The next connector call fails, and you must approve the connector again.
- To stop access entirely, stop the tunnel and the server.
- To change the passphrase, run `--hash-passphrase` again and restart the server with the new
  `MCP_OAUTH_PASSPHRASE_HASH`.

### What is and is not tested

- **Tested in this repository:** the smoke script covers the full OAuth flow over HTTP. It checks the
  discovery documents, the 401 with `WWW-Authenticate`, dynamic registration, PKCE, the consent
  approval, the token exchange, an MCP `initialize` and `tools/list` with the token, refresh
  rotation (the old refresh token is refused), and a wrong `code_verifier` (refused).
- **Not tested:** a connection from claude.ai itself. We have not confirmed that claude.ai accepts
  this server's metadata, registration response or token format. The first real connection is the
  test that matters.
- **Tested offline:** refresh-token reuse revokes the whole family (including tokens from later
  rotations), leaves other authorizations working, and is not triggered by another client. The
  lockout tests cover the socket-IP default, the forwarded-header opt-in, and a spoofed header that
  is ignored by default.
- **Not covered:** denial of service. Anyone who can reach the URL can send requests. The
  passphrase lockout limits guessing only, and the lockout counter resets when the server restarts.
- **No TLS here.** The tunnel provides HTTPS. Do not expose the plain HTTP port directly.

- `search_live(question, k)`: like `search_papers` but over recently added papers from the live feed (a separate index, never the frozen evaluation corpus). Build it with `uv run python scripts/update_live.py` then `uv run python scripts/index_live.py`. It returns a clear error until papers are indexed, and a running server must be restarted to see papers indexed after it started. The HTTP API has the same thing at `POST /search/live`.
