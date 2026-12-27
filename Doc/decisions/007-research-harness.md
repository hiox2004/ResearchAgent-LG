# ADR 007: a research harness for Claude, not a competing agent

**Status:** accepted.

## Context

Each `search_papers` call is stateless. Claude (with its own web search and Haiku-class subagents)
loses what it learned between steps and re-reads raw results, which costs tokens and depth. The
first idea was an orchestrator and workers built into this project. Local workers (Qwen 3B on a
4 GB GPU) are the wrong tool: our own measurements show the 3B grader loop has no proven benefit
and costs about 35 s per question. A second orchestrator would also copy what the chat client
already does, worse.

## Decision

This project is a **harness**. Claude stays the researcher and keeps all its capabilities. The MCP
server adds four things:

1. **Memory:** a per-session ledger (sessions, sources, findings, open questions, ruled-out leads)
   in SQLite (`data/research.db`, ADR 004).
2. **A verification gate:** a finding is `verified` only if its quote appears in a registered
   source. Papers are checked against the PDF page; web pages are checked against a snapshot that
   the server fetched itself, so the model cannot supply fake page text.
3. **Token thrift:** bounded tool outputs, a bounded session brief, a "do we already know this?"
   lookup, and per-session output-size accounting.
4. **Guidance:** a `research_protocol` MCP prompt.

Workers are Haiku subagents spawned by the chat client. This project does not call any model API.

## What this cannot do

- **It directs, it does not force.** Claude can ignore the protocol. The only hard guarantee is the
  gate: an unverified claim never reaches `session_report`.
- **Token numbers are output sizes (characters / 4), not billing tokens**, and exclude reasoning.
- **A verified quote proves the source says it, not that the source is right.** Web pages change
  and vary in quality; the ledger records the source type and fetch time.

## Security

- `register_source` makes the server fetch a URL the model chose. Mandatory guards: https only,
  the resolved IP must be public (no loopback, private, link-local or reserved ranges), redirects
  are re-checked hop by hop, a 2 MB cap, a 10 s timeout, text and PDF content types only, and a
  generic User-Agent. The page body is never returned to the caller.
- Claims and quotes are the model's text and are treated as untrusted when echoed back.

## How we will know it helps

A multi-hop question set (`evals/research/`) run in two arms (plain `search_papers` vs the
harness) scoring fact coverage against tokens per verified finding. A loss is reported as a loss.

## Outcome so far (added after two experiments)

- **Single questions** (Doc/RESULTS.md 2f): a tie, tokens +2.2%.
- **Multi-turn threads** (Doc/RESULTS.md 2g, rules written before the run): the memory claim is
  **not supported**. On follow-up turns the harness used 8.2% more real subagent tokens and made
  more searches than a baseline that was given the earlier answers as text.
- **The gate:** an earlier version of this note said the gate held (0 unverified findings against 5). That was wrong: a quote-matcher bug rejected a genuine quote and the scorer double counted. Fixed: 0 against 0. The experiments show no gate benefit.
- **Consequence for the decision:** the harness is kept as a verified-citation layer, not sold as
  a token saver or as improving worker output. The session memory is retained (it works and costs little) but is not claimed to
  help; a different test (a longer thread, or a worker that must start cold) would be needed to
  show a benefit, and none is planned. This decision is revisited if such a test is run.
