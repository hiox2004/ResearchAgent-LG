# MCP server: research-agent

The research agent can run as an [MCP](https://modelcontextprotocol.io) server. An MCP client
such as Claude Code or Claude Desktop starts it as a child process and calls its tools over
stdio. The server is a thin edge over the same `ResearchService` the HTTP API uses, so it
returns the same verified evidence the evals measured.

The server has 17 tools and one prompt. Six are search, listing and notes tools
(`search_papers`, `search_live`, `list_corpus`, `save_note`, `recall_notes`, `whats_new`). Eleven
are the research harness tools, documented in [Research tools](#research-tools-adr-007) below.

## Prerequisites

The server only reads what is already on disk. Build these first, in order:

1. Corpus: `uv run python scripts/fetch_papers.py` (writes `corpus_manifest.json` and the PDFs).
2. Chunks: `uv run python scripts/build_chunks.py`.
3. Vector index: `uv run python scripts/index_chunks.py`.

If one is missing, the first tool call returns an error that names this list. Server start
itself does not load the corpus, so a broken setup shows up on the first call, not at launch.
The research tools need only the corpus manifest and PDFs (step 1), not the vector index.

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

- `src/research_agent/mcp_server/server.py`: the six search, listing and notes tools
  (`search_papers`, `search_live`, `list_corpus`, `save_note`, `recall_notes`, `whats_new`) and
  `create_server()`, which also registers the research tools.
- `src/research_agent/research/tools.py`: the 11 research tools and the `research_protocol` prompt.
- `scripts/serve_mcp.py`: runs the server over stdio.
- `tests/test_mcp_server.py`: tests with a fake service. Run with `uv run pytest tests/test_mcp_server.py -q`.


## Extra tools (Phases 10 and 12)

- `save_note(text, tags)` and `recall_notes(query, limit)`: the user's own notes in `data/notes.db` (SQLite). Notes are never paper evidence and are never indexed with the papers.
- `whats_new(days, topic)`: recent papers from the live feed (`scripts/update_live.py`), separate from the frozen eval corpus. Returns an empty list with a hint until the feed has been run.
- `search_live(question, k)`: like `search_papers` but over recently added papers from the live feed (a separate index, never the frozen evaluation corpus). Build it with `uv run python scripts/update_live.py` then `uv run python scripts/index_live.py`. It returns a clear error until papers are indexed, and a running server picks up papers indexed after it started (the live service reloads when the index stamp changes). The HTTP API has the same thing at `POST /search/live`.

## Research tools (ADR 007)

Eleven tools and one prompt from `src/research_agent/research/tools.py`, on the same server. They
give Claude a session memory and a gate: a finding counts as verified only when its quote is in a
source the server holds (a paper's PDF page, or a web page snapshot that the server fetched).
Unverified findings are stored, but they never appear in a brief or a report. The tools do not
search and do not call a model. Search is still `search_papers`, `search_live`, or the client's own
web search. The design is in `Doc/decisions/007-research-harness.md`; the workflow and the
measurements are in `Doc/RESEARCH.md`.

Every tool except `open_session` takes `session_id`. An unknown id is an error that says to call
`open_session` first. Each reply's size is recorded for the session's usage totals.

| Tool | Arguments | Returns |
|---|---|---|
| `open_session` | `goal` (up to 1000 characters), `resume_session_id` (default `""`) | New session: `session_id`, `goal`. With `resume_session_id`: the brief of that session, plus `resumed: true` and `new_question`. |
| `session_brief` | `session_id`, `token_budget` (default 800; clamped to 200 to 3000) | `session_id`, `goal`, `text`, `approx_tokens`, `truncated` (counts of items left out) |
| `check_known` | `session_id`, `query`, `limit` (default 5; clamped to 1 to 25) | `count`, `matches`: verified findings with `id`, `claim`, `source`, `stance`, `verified` |
| `register_source` | `session_id`, `kind` (`web` or `paper`), `ref` (an https URL for `web`; an arXiv id for `paper`, a `paper:` prefix is removed) | `source_id`, `kind`, `title`, `url`. The page body is never returned. |
| `record_finding` | `session_id`, `claim` (up to 500 characters), `quote` (up to 1500), `source` (a `source_id`, or an arXiv id for a paper), `page` (1-based; required for a paper), `stance` (default `supported`) | `finding_id`, `verified`, `failures`, `duplicate`, `support` (see below) |
| `set_finding_stance` | `session_id`, `finding_id`, `stance` (`supported`, `contested` or `ruled_out`) | `finding_id`, `stance` |
| `add_open_question` | `session_id`, `text` (up to 300 characters) | `question_id`. An unresolved question with the same text returns the existing one. |
| `resolve_question` | `session_id`, `question_id`, `resolution` (kept to 300 characters) | `question_id`, `resolved` |
| `get_findings` | `session_id`, `stance` (optional), `verified_only` (default true), `limit` (default 10; clamped to 1 to 25), `offset` (default 0) | `total`, `findings` (a page) |
| `session_report` | `session_id` | `report` (markdown), `verified_supported`, `unverified_omitted`, `usage`. It also closes the session. |
| `session_stats` | `session_id` | `calls`, `approx_out_tokens`, `tokens_per_verified_finding`, `by_tool`, `note` |

Each `usage` and `session_stats` block carries the note `approximate: output size only, excludes
model reasoning`. The numbers are JSON characters divided by 4.

### The `research_protocol` prompt

The server also offers one MCP prompt, `research_protocol`. It returns the eight-step workflow
text: open the session once, call `check_known` before searching, split the goal into open
questions, have workers register and quote sources, record findings, read `session_brief`, mark
contradicted claims with `set_finding_stance`, and finish with `session_report`. The prompt is
guidance only; the server cannot make a client follow it.

### Resuming a session: `open_session(goal, resume_session_id=...)`

Passing an existing session id returns that session's brief at the default budget (800 tokens),
with `resumed: true` and the new goal echoed as `new_question`. It does not open a new session.
The new goal is not stored as a question or finding. Use the same id for later calls. An id that
does not exist is an error.

### The `support` hint on `record_finding`

`record_finding` returns `support: {hint, missing_numbers, overlap}` from
`research/claim_support.py`. It is a heuristic and never changes `verified`:

- `hint` is `false` when a number in the claim does not appear in the quote, or when fewer than
  20 percent of the claim's content words (stopwords removed, light stemming) appear in the quote.
  Names such as `GPT-4` and bare years from 1900 to 2099 are ignored.
- `missing_numbers` lists the numbers from the claim that the quote lacks.
- `overlap` is the share of claim words found in the quote.

The function also computes a `reasons` list, but the tool does not return it.

### Data files

- `data/research.db`: the ledger, a SQLite database in WAL mode (so `research.db-wal` and
  `research.db-shm` sit beside it). It holds sessions, sources, findings, open questions and usage
  rows. It is created on the first research call and is separate from Qdrant.
- `data/web/<first 12 hex characters of the sha256>.txt`: web snapshots, the visible text of each
  fetched page. The name is a hash of the text, so the same text always gets the same file.
- `data/corpus_manifest.json`, `data/metadata/` and `data/live/`: read by `register_source` (paper)
  and by the gate, which opens the PDFs they point to. The research tools never write them.

No tool deletes data. To wipe research data by hand, see `Doc/RESEARCH.md`, section 5.

### Limits

- **Size caps.** Over-limit `goal`, `claim`, `quote`, `text` and `ref` input is rejected with an
  error, not cut. `resolution` is cut to 300 characters. Numeric arguments outside their range
  (`token_budget`, `limit`) are clamped.
- **Quote checks.** A quote shorter than 20 normalized characters fails with `quote_too_short`.
  A paper quote needs a page (`page_required`), must be on that page of the PDF
  (`quote_not_found`), and the page must exist (`page_out_of_range`). A paper whose PDF is missing
  or unreadable fails with `source_missing`. A web quote is checked against the stored snapshot
  text; the page number is ignored. A snapshot whose text no longer matches its hash fails with
  `source_missing`.
- **Web fetching.** `register_source` accepts only https on port 443, with no credentials, and only
  public addresses (every address the host resolves to is checked). It follows at most 5 redirects,
  reads at most 2 MB, times out after 10 seconds, accepts `text/html`, `text/plain` and
  `application/pdf`, and refuses a page with fewer than 200 characters of text. The check is a
  strong filter, not a proof: DNS rebinding is not closed (see the module docstring in
  `src/research_agent/research/sources.py`).
- **A verified quote is not a true claim.** It proves the source contains the quote. It does not
  prove the source is right, current or fair. The `support` hint is only a heuristic.
- **Duplicates.** A `duplicate: true` reply returns the earlier finding with its original
  `verified` and `failures`. The new claim and stance are discarded.
- **Closed sessions.** `session_report` closes its session, but the other tools check only that
  the id exists, so they still accept calls on a closed session.
- **No delete tool.** Removing one session by hand is not supported.
- **Token numbers are rough.** They are output sizes, excluding Claude's reasoning and input. They
  are not billing figures.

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
