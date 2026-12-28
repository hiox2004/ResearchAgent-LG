# Research harness: how to use it

This guide is for a developer who runs this project's MCP server in Claude Code or Claude Desktop.
MCP (Model Context Protocol) is the way a chat client calls tools on a local program. The
research tools are part of the same server as `search_papers`. See `Doc/MCP.md` for how to
register the server. The same registration works here.

The design record is `Doc/decisions/007-research-harness.md`. This guide describes what the code
does today.

## 1) What this is and is not

This is a harness. It is a set of tools that Claude calls while it does research. It does three
things:

- **Memory.** A session stores its goal, sources, findings, open questions and ruled-out leads in
  a local SQLite database. SQLite is a single-file database. Claude can read a short summary of
  that memory instead of re-reading old search results.
- **A verification gate.** A finding is marked verified only if its quote appears in a source the
  server holds. For a paper, the server checks the stored PDF page. For a web page, the server
  fetches the page itself and checks the quote against that copy. The model cannot supply the
  page text. Unverified findings are stored, but they never appear in a brief or a report.
- **Short outputs.** Each tool returns a small, bounded answer. The server counts the size of each
  answer, so a run can be measured.

This is not an agent. It does not call a language model. It does not decide what to search. Claude
stays the researcher, and it keeps its own web search and its own subagents.

The limit is important. The harness directs Claude. It cannot force Claude. Claude can skip
`check_known`, ignore the protocol, or never call `session_report`. The one hard rule is the gate.
An unverified claim never reaches `session_report`.

Two more limits:

- A verified quote proves that the source says the quote. It does not prove that the source is
  right. Web pages can be wrong, old or biased.
- The token numbers are rough. They are sizes of tool output, not billing tokens. See section 6.

## 2) A worked example session

This is a short transcript of the calls Claude makes. The JSON is shaped like the real replies. The
ids and the URL are examples. Your ids will differ.

**1. Start the session.**

```json
// open_session(goal)
{"goal": "Does retrieval-augmented generation reduce factual errors in question answering?"}

// returns
{"session_id": "s_7f2c1a", "goal": "Does retrieval-augmented generation reduce factual errors in question answering?"}
```

**2. Check memory before searching.**

```json
// check_known(session_id, query)
{"session_id": "s_7f2c1a", "query": "retrieval augmented generation factual errors"}

// returns
{"count": 0, "matches": []}
```

Nothing is known yet, so the search goes ahead.

**3. Split the goal into sub-questions.**

```json
// add_open_question(session_id, text)
{"session_id": "s_7f2c1a", "text": "Which benchmarks show a drop in errors with retrieval?"}
// returns
{"question_id": 1}
```

A second call adds `"Do retrieval gains depend on the retriever quality?"` and returns
`{"question_id": 2}`.

**4. A worker registers a web page.**

```json
// register_source(session_id, kind, ref)
{"session_id": "s_7f2c1a", "kind": "web", "ref": "https://example.com/rag-benchmark-notes"}

// returns
{"source_id": "web:3f9c2a1b7d04", "kind": "web", "title": "RAG benchmark notes", "url": "https://example.com/rag-benchmark-notes"}
```

The server fetched the page and saved its text. The page body is not in the reply.

**5. A worker records a claim with a verbatim quote (verified).**

```json
// record_finding(session_id, claim, quote, source, page, stance)
{"session_id": "s_7f2c1a",
 "claim": "Retrieval lowered the error rate on the QA benchmark in this write-up.",
 "quote": "with retrieval, the error rate fell from 31 percent to 18 percent",
 "source": "web:3f9c2a1b7d04"}

// returns
{"finding_id": 1, "verified": true, "failures": [], "duplicate": false,
 "support": {"hint": true, "missing_numbers": [], "overlap": 0.375}}
```

**6. A worker records a claim with a quote that is not in the source (rejected).**

The worker paraphrased the quote and changed a number.

```json
// record_finding(...)
{"session_id": "s_7f2c1a",
 "claim": "Retrieval halved the error rate.",
 "quote": "retrieval halved the error rate on every benchmark",
 "source": "web:3f9c2a1b7d04"}

// returns
{"finding_id": 2, "verified": false, "failures": ["quote_not_found"], "duplicate": false,
 "support": {"hint": true, "missing_numbers": [], "overlap": 1.0}}
```

The finding is stored for audit. It will never show in `session_brief` or `session_report`. The
worker should read `failures`, fix the quote, and record again. The `support` field is a hint
computed from the claim and the quote. It does not change `verified`, and here it says the words
match even though the quote is not in the source. The gate, not the hint, decides. If the quote is correct but the
claim is wrong, the worker can record the claim with `stance` set to `ruled_out` later.

Other failure codes you may see: `source_missing` (the source id is not known to the server),
`quote_too_short`, `page_required` (a paper needs a page number) and `page_out_of_range`.

**7. Read the state in a few hundred tokens.**

```json
// session_brief(session_id, token_budget)
{"session_id": "s_7f2c1a", "token_budget": 800}

// returns
{"session_id": "s_7f2c1a",
 "goal": "Does retrieval-augmented generation reduce factual errors in question answering?",
 "text": "GOAL: Does retrieval-augmented generation reduce factual errors in question answering?\nOPEN:\nQ1 Which benchmarks show a drop in errors with retrieval?\nQ2 Do retrieval gains depend on the retriever quality?\nSUPPORTED:\nF1 Retrieval lowered the error rate on the QA benchmark in this write-up. (example.com)",
 "approx_tokens": 96,
 "truncated": {"supported": 0, "contested": 0, "ruled_out": 0, "open_questions": 0}}
```

Finding 2 is not in the brief, because it is not verified.

**8. Close the question and write the report.**

```json
// resolve_question(session_id, question_id, resolution)
{"session_id": "s_7f2c1a", "question_id": 1, "resolution": "Yes, on the QA benchmark in the write-up (F1)."}
// returns
{"question_id": 1, "resolved": true}

// session_report(session_id)
{"session_id": "s_7f2c1a"}

// returns (report shortened)
{"report": "# Does retrieval-augmented generation reduce factual errors in question answering?\n\n## Findings\n\n1. Retrieval lowered the error rate on the QA benchmark in this write-up. [1]\n\n## Sources\n\n[1] example.com, RAG benchmark notes, https://example.com/rag-benchmark-notes\n\n## Gaps\n\n- Do retrieval gains depend on the retriever quality?\n\n1 unverified claims were omitted.\n",
 "verified_supported": 1,
 "unverified_omitted": 1,
 "usage": {"calls": 9, "approx_out_tokens": 610, "tokens_per_verified_finding": 610.0,
           "by_tool": {"session_brief": {"calls": 1, "approx_out_tokens": 96}},
           "note": "approximate: output size only, excludes model reasoning"}}
```

`session_report` also closes the session. The `usage` numbers in this example are illustrative.

## 3) Tool reference

There are 11 tools. The server also has one prompt, `research_protocol`, which returns the
workflow in section 4. "Tokens" below means the output size divided by 4 (see section 6). The
figures are rough. They are bounded by the limits in the code, not measured on a real run.

| Tool | Arguments | Returns | Rough output cost |
|---|---|---|---|
| `open_session` | `goal`, `resume_session_id` (optional) | `session_id`, `goal`. With `resume_session_id`: the brief (`text`, `approx_tokens`, `truncated`), `resumed: true` and `new_question` instead | Tiny. A few dozen tokens. With resume, the brief is capped at the default 800 tokens. |
| `session_brief` | `session_id`, `token_budget` (200 to 3000, default 800) | `text` with goal, open questions and verified findings, `approx_tokens`, `truncated` counts | Capped by `token_budget`. Default cap 800 tokens. |
| `check_known` | `session_id`, `query`, `limit` (1 to 25, default 5) | `count`, `matches` of verified claims | Up to `limit` short lines. |
| `register_source` | `session_id`, `kind` (`web` or `paper`), `ref` (https URL, or arXiv id for `paper`) | `source_id`, `kind`, `title`, `url` | Small. The page body is never returned. |
| `record_finding` | `session_id`, `claim`, `quote`, `source`, `page`, `stance` (default `supported`) | `finding_id`, `verified`, `failures`, `duplicate`, `support` (`hint`, `missing_numbers`, `overlap`; a hint only, never changes `verified`) | Small. Grows only with the `failures` list. |
| `set_finding_stance` | `session_id`, `finding_id`, `stance` (`supported`, `contested`, `ruled_out`) | `finding_id`, `stance` | Tiny. |
| `add_open_question` | `session_id`, `text` | `question_id` | Tiny. Duplicates are merged. |
| `resolve_question` | `session_id`, `question_id`, `resolution` (kept to 300 characters) | `question_id`, `resolved` | Tiny. |
| `get_findings` | `session_id`, `stance`, `verified_only` (default true), `limit` (1 to 25, default 10), `offset` | `total`, `findings` page | Up to `limit` short lines. Use only when the brief says items were omitted. |
| `session_report` | `session_id` | `report` (markdown), `verified_supported`, `unverified_omitted`, `usage` | Grows with the number of verified supported findings. Closes the session. |
| `session_stats` | `session_id` | Calls, approximate output tokens, tokens per verified finding, per tool | Tiny. |

Paper ids passed as `source` to `record_finding` (for example `2005.11401`) work without a prior
`register_source` call, if the paper is in the frozen or live corpus.

## 4) Running research with Haiku subagents from Claude Code

The aim is deeper research with fewer tokens. Each worker gets one small question and only the
tools it needs. The orchestrator (the main Claude session) keeps the memory in the ledger, not in
its own context.

The protocol is the text of the `research_protocol` prompt. It is:

1. `open_session(goal)` once. Keep the `session_id` and pass it to every later call. For a follow-up
   question in an earlier session, call `open_session(goal, resume_session_id=...)`: it returns the
   verified brief in the same call (section 8, second experiment). For a follow-up
   question in an earlier session, call `open_session(goal, resume_session_id=...)`: it returns the
   verified brief in the same call (section 8, second experiment).
2. Before searching, call `check_known(session_id, query)`. If a verified finding already answers
   the question, use it and skip the search.
3. Split the goal into small sub-questions with `add_open_question`. Give each one to a cheap
   subagent with only that sub-question and what it needs, never the whole thread.
4. A worker searches (`search_papers`, `search_live`, or a web search). For a web page, it calls
   `register_source(session_id, "web", url)` so the server takes a snapshot. Then it quotes from
   that page.
5. A worker records each finding with `record_finding(session_id, claim, quote, source, page)`.
   The quote must be copied word for word. Only verified findings count. The worker reads
   `failures` and fixes the quote or page if the check fails.
6. Call `session_brief(session_id)` to see the state in a few hundred tokens. Do not re-read raw
   search results that were already recorded.
7. Mark disproved or contradicted claims with `set_finding_stance` (`contested` or `ruled_out`).
   Close questions with `resolve_question`.
8. Stop when new searches add no verified findings. Then call `session_report(session_id)`.

Instruction block to paste into a Claude Code session. Replace the goal and the session id:

```text
Research goal: <the goal>. The research session id is <session_id>, opened with open_session.

Work with the research-agent MCP tools using this protocol:
- Before any search, call check_known with your query. If it returns a verified match, use it.
- Use the open questions in session_brief. Start one Haiku subagent per open question.
- Give each subagent ONLY: its one sub-question, the session_id, and the tools it needs.
  Do not paste the whole conversation or the other questions.
- Each subagent searches (search_papers, search_live, or web search). For a web page it calls
  register_source(session_id, "web", url) first, then copies quotes word for word.
- Each subagent records each finding with record_finding(session_id, claim, quote, source, page).
  If verified is false, read failures, fix the quote or page, and record again.
  Unverified claims are never reported; do not try to force them through.
- After each batch of subagents, call session_brief(session_id). Do not re-read raw results.
- Use set_finding_stance for claims that other sources contradict, and resolve_question when a
  question is answered.
- Stop when a new round adds no verified findings. Then call session_report(session_id) and
  use its report as the final answer. Cite only numbered verified findings.
```

Notes on this approach:

- Subagents do not share memory with the orchestrator. The ledger is the shared memory. That is
  the point of the design.
- A subagent that does not call the tools produces no record. The orchestrator then has to record
  or re-run the work. This is the "directs, does not force" limit.
- The subagents need their tools granted in Claude Code. The tool names start with
  `mcp__research-agent__`.

## 5) Where data lives, and how to wipe a session

- `data/research.db`: the ledger (SQLite). It holds sessions, sources, findings, open questions and
  the usage counts. It is separate from the paper corpus and from the Qdrant vector index. The
  embedded Qdrant lock on `data/qdrant` does not touch this file.
- `data/web/`: the web snapshots. Each file is `<first 12 hex characters of the sha256>.txt`. The
  name is the hash of the text, so the same text always gets the same file.
- `data/corpus_manifest.json`, `data/metadata/` and the live feed files are read by
  `register_source` for papers. They are not written by the research tools.

There is no delete tool. To wipe research data:

1. Stop the server. In Claude Code, run `/mcp` and disable `research-agent`, or end the session.
   In Claude Desktop, quit the app.
2. Delete `data/research.db`. This removes every session.
3. Optionally delete `data/web/`. The snapshots are shared by content. If you delete them, the
   quotes that cite them can no longer be checked again. Do this together with step 2.

To remove only one session, there is no built-in command. Editing the SQLite file by hand is
possible but not supported.

## 6) Token accounting

- **What is counted.** The server measures each reply as the length of its JSON text in
  characters. It divides by 4 to get an approximate token count. The rule is in
  `src/research_agent/research/usage.py`.
- **What is not counted.** The model's reasoning. The input that Claude reads, such as the prompts,
  the tool descriptions and the chat history. The cost of the subagents' own calls. The cost of
  search results that Claude reads from its own web search, which the server never sees.
- **What the numbers mean.** `tokens_per_verified_finding` is the output tokens of the session
  divided by the number of verified supported findings. It is a proxy. It is useful for comparing
  two runs of the same task. It is not a bill, and it understates the real cost.
- Every summary carries the note `approximate: output size only, excludes model reasoning`.
  Keep that note if you quote the numbers.

## 7) Security and limits

**`register_source` fetches URLs that the model chose.** The server makes a network request on
the model's behalf. A web page can steer the model. So the server applies these checks before
and during every fetch:

- Only `https` URLs. Only the default port 443. No credentials in the URL.
- Every address the host name resolves to must be public. Loopback, private, link-local and
  reserved ranges are refused. A literal IP address in the URL is checked the same way.
- Redirects are followed by the server, not the HTTP library. Each new target is checked again.
  At most 5 redirects.
- At most 2 MB of body. A 10 second timeout.
- Only `text/html`, `text/plain` and `application/pdf` are accepted.
- A generic User-Agent (`research-harness/0.1`).
- The page body is never returned to the caller. Error messages do not include page text.
- Claims and quotes are the model's own text. The server sanitizes them before echoing them back,
  so they cannot look like tags or section headers.

**The DNS-rebinding risk is not closed.** DNS rebinding is a trick where a host name first
resolves to a public address, then to a private one. The server checks the address, then the HTTP
library resolves the name again to connect. A hostile DNS server can answer differently the second
time. The check can be bypassed. The guard is a strong filter, not a proof. The fix would be to
connect to the exact address that was checked, or to run the server where it has no route to
private networks. Neither is in place. See the module docstring in
`src/research_agent/research/sources.py`.

**Web pages change.** Each web source records the sha256 of the saved text, the final URL after
redirects, and the fetch time (`fetched_at`). A later reader can see when the page was read and
whether the text has changed since. The server does not re-fetch pages on its own.

**A verified quote is not a true claim.** Verification proves that the quote is in the snapshot.
It does not prove that the source is correct, current or fair. Read the source type and the fetch
time before you rely on a finding.

**Unverified claims are stored, but never reported.** They are kept for audit. They never appear
in `session_brief`, `session_report`, or the supported list. `session_report` only counts them.

**The ledger does not depend on Qdrant.** The paper index uses an embedded Qdrant store, which
allows one process at a time. The ledger is a separate SQLite file, so the research tools work
even when the Qdrant lock is held. Paper registration reads the corpus manifests, though, so it
needs the corpus files to exist.

## 8) How we measure it

- `evals/research/questions.json` is the multi-step question set (18 questions, agent-drafted,
  not human-reviewed). `scripts/score_research.py` re-verifies every returned quote against the
  PDF and scores fact coverage, tool calls and output size per arm.
- `scripts/mcp_shim.py` lets a subagent that only has a shell call the running server's tools
  and logs the size of every answer. The experiment ran a Haiku subagent per question and arm,
  with the server on loopback and a bearer token.
- **First result (8 questions, 16 runs, section 2f of Doc/RESULTS.md):** no measurable difference.
  Coverage 0.27 (harness) vs 0.29 (plain search); real subagent tokens +2.2% for the harness,
  because the fixed per-run overhead (about 48k to 52k tokens) dominates. Single-question
  sessions give the ledger little to remember, so the experiment does not test the main idea.
  The next test was a multi-turn research thread.
- **Second result (5 threads, 13 turns, 26 runs, section 2g):** memory not supported. Resuming a session
  returns the brief in the same call (`open_session(goal, resume_session_id=...)`, added so agents
  need not remember to ask), yet on follow-up turns the harness used 8.2% more real tokens
  (403,512 vs 373,029) and made more searches (35 vs 24) than a baseline given the earlier
  answers as text. (An earlier version claimed the gate held, 0 unverified against 5; that was a
  matcher bug plus double counting, corrected in section 2g: both arms 0.) `scripts/score_threads.py`
  applies the rules written before the run in `evals/research/THREADS.md`.
- Raw files: `evals/research/experiment-v0/`, `evals/research/experiment-v1/`.
- **Claim-support hint.** The gate checks that a quote is on a page, not that it backs the claim.
  `record_finding` therefore also returns `support: {hint, missing_numbers, overlap}` from
  `research/claim_support.py`: a number in the claim that is absent from the quote (names such as
  GPT-4 and bare years are ignored), or fewer than 20 percent of the claim's content words in the
  quote, gives `hint: false`. It never changes `verified`. On the 59 findings of the first
  experiment it flagged 4 (after one tuning pass made on those same findings, so the rate is not
  out-of-sample; no human labels exist, so precision and recall are unknown).
