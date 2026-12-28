# ResearchAgent-LG

A research assistant over ML/AI papers. It serves verified, verbatim quotes with page numbers over MCP (Model Context Protocol), so a chat client such as Claude Code or Claude Desktop can search the corpus, and over HTTP for web clients. It is built on RAG (retrieval-augmented generation) and LangGraph, and it is designed to be measurable, traceable and reproducible from the first commit. The core of the project is retrieval whose quotes are checked against the real PDF page; the aim is a report where every claim points to a real passage. Quotes are verified; whether a quote supports the claim written next to it is not checked. It runs at zero cost, with local models only, and it never generates answers itself: the chat client writes the answer and cites the quotes.

> **Status: retrieval, evals and the MCP/API edges are built; the research harness is experimental and has not been shown to help.** Phases 0 to 14 have code in some state (see the table below). What is proven and what is not is listed in [Proven vs not proven](#proven-vs-not-proven). Architecture: [Doc/ARCHITECTURE.md](Doc/ARCHITECTURE.md). Results ledger: [Doc/RESULTS.md](Doc/RESULTS.md). Guided diagram tour: [Doc/learn/index.html](Doc/learn/index.html) (eleven chapters; chapter 11, [Doc/learn/11-research-harness-and-honest-results.html](Doc/learn/11-research-harness-and-honest-results.html), covers the research harness and its honest results). Plan: [Doc/PLAN.md](Doc/PLAN.md).

## Headline results

Numbers are from the held-out gold-v2 split, passage level, k=5, against the frozen eval corpus `eval-snapshot-v1` (100 arXiv papers). Source: [Doc/RESULTS.md](Doc/RESULTS.md), section 2b. 95% intervals are bootstrap intervals over questions.

| Retriever | test recall@5 [95% CI] (n=32) | test MRR | test nDCG | dev recall@5 [95% CI] (n=58) | dev MRR | dev nDCG |
| --- | --- | --- | --- | --- | --- | --- |
| Vector (bge-small) | 0.688 [0.52, 0.84] | 0.425 | 0.478 | 0.509 [0.39, 0.64] | 0.337 | 0.375 |
| BM25 | 0.766 [0.62, 0.91] | 0.601 | 0.640 | 0.690 [0.58, 0.81] | 0.476 | 0.523 |
| Hybrid (BM25 + vector, RRF) | 0.797 [0.66, 0.92] | 0.594 | 0.642 | 0.647 [0.53, 0.76] | 0.452 | 0.497 |
| Vector + rerank | 0.781 [0.64, 0.91] | 0.652 | 0.676 | 0.612 [0.48, 0.73] | 0.462 | 0.498 |
| **Hybrid + rerank (the service retriever)** | **0.812 [0.67, 0.92]** | **0.630** | **0.666** | **0.741 [0.62, 0.84]** | **0.546** | **0.588** |
| Hybrid + rerank + verify loop (Qwen2.5 3B grader) | 0.812 [0.67, 0.92] | 0.672 | 0.696 | not run | not run | not run |

What the paired comparisons say (same questions, bootstrap of per-question differences; "significant" means the interval excludes 0):

- **Vector to hybrid + rerank is significant** on test MRR (+0.205 [+0.057, +0.363]) and on dev recall (+0.233 [+0.086, +0.379]) and dev MRR.
- **Fusion adds nothing provable over BM25 alone.** BM25 to hybrid: dev -0.043 recall, test +0.031 recall; both intervals include 0.
- **Reranking's gain is not proven over BM25 alone.** BM25 to hybrid + rerank: +0.052 dev and +0.047 test recall, intervals include 0. Hybrid + rerank is still the best-scoring row on both splits.
- **The verify loop gives no recall gain, and its small ranking gain did not replicate.** On the chunk-2 index the loop raised test MRR by +0.062 [+0.022, +0.114] (nDCG +0.045 [+0.016, +0.085]), but on the dev split the same loop gives MRR +0.022 [-0.069, +0.112] and nothing significant, and it shows no recall gain on either split. It costs about 20 grader calls (roughly 35 s) per question, and on the older gold-v1 set it was not significant either. Treat it as unproven (Doc/RESULTS.md, section 2d).
- **Chunker fix (chunk-2) did not measurably change scores.** Hybrid + rerank recall: test unchanged (0.812), dev 0.741 to 0.724 (interval -0.052 to 0.000, includes 0). Every interval includes zero. The gold-v2 set has no appendix questions, so a separate 14-question appendix set measures the benefit: hybrid retrieval reaches 0.714 recall@5 and hybrid + rerank 0.643, versus at most 0.07 before the fix (a derived counterfactual, n=14, agent-drafted; Doc/RESULTS.md sections 2c and 2e).

Caveats, in plain words:

- **The gold set is agent-drafted and agent-audited, not human-reviewed.** No human has read the set yet. A list of the 15 least certain questions for a person to check is in [evals/gold/HUMAN_SPOT_CHECK.md](evals/gold/HUMAN_SPOT_CHECK.md). Treat absolute numbers as indicative; compare rows against each other.
- **The test split has 32 questions**, so its intervals are about plus or minus 0.12. Do not read a higher test score than dev as meaningful.
- **Fusion and reranking are not proven better than BM25 alone.** The v1 headline of 0.894 recall was on an easier, smaller set and should not be quoted as the system's strength.
- **The verify loop has no proven benefit.** A test-split ranking gain did not replicate on dev.
- **Nothing is generated.** These numbers measure retrieval and citation checks, not answer quality. No answer-quality metric exists yet.

The earlier gold-v1 results (33 questions, easier) are kept as history in [Doc/RESULTS.md](Doc/RESULTS.md), sections 2 and 3.

## Research harness for Claude (experimental: built, benefit not shown)

This is the project's secondary, experimental part. The aim was research with depth, not one-shot lookup, without burning tokens. Two experiments found no benefit (below). The design decision (ADR 007): **this project does not compete with Claude as a researcher. It is the harness Claude uses.** Claude keeps its web search and its Haiku subagents. The MCP server adds what Claude lacks:

- **Memory across steps.** A per-session ledger of claims, sources, open questions and ruled-out leads, so a follow-up builds on earlier output (`open_session`, `session_brief`, `check_known`, `record_finding`).
- **A verification gate.** A finding counts only if its quote really appears in a registered source: a paper page, or a snapshot of a web page that the server fetched itself (https only, public addresses only, redirects re-checked). Unverified claims are stored for audit but never reach the brief or the report.
- **Short outputs and a size count.** Every reply is bounded; the output size of each session is recorded.
- **Guidance.** A `research_protocol` prompt: check what is known first, give each cheap subagent one sub-question, register sources, stop when searches add nothing.

It directs; it cannot force. Claude can ignore the protocol. The gate checks that a quote is on a page; it does not check that the quote supports the claim. Details: [Doc/RESEARCH.md](Doc/RESEARCH.md).

| Piece | Status |
| --- | --- |
| Verified retrieval (hybrid + rerank, verified quotes with page numbers) | Built and measured. Every quote search returns passes the PDF-page check the research gate uses: 450/450 on the 90 gold-v2 questions (97.8% before a fix found in review; Doc/RESULTS.md 2h). It does not check that a quote supports the claim written next to it |
| Session ledger, verification gate, web snapshots with network safety checks, brief and report, usage counting (11 MCP tools) | Built, covered by the 803 offline tests, smoke-tested on real data (a real paper quote verified, a fabricated one rejected, private addresses refused, a real arXiv page snapshotted) |
| Cheap workers (Haiku subagents) driven through the tools | Works in practice (42 Haiku runs across the two experiments: 16 and 26), but the orchestration lives in prompts, not code |
| **Does it beat plain search?** | **No.** Single questions (8 questions): coverage 0.27 vs 0.33 (rescored after a matcher fix; 0.29 as first published), tokens +2.2% ([section 2f](Doc/RESULTS.md)). Multi-turn threads (8 follow-up turns): the harness used 8% more real tokens and more searches; the memory claim is **not supported** ([section 2g](Doc/RESULTS.md)) |
| What the harness does show | Nothing yet beyond the retrieval itself. An earlier claim that the gate gave 0 unverified findings against 5 was **wrong**: it came from a quote-matcher bug (a real quote with a PDF line break was rejected) and double counting. Fixed and rescored: 0 against 0 ([section 2g](Doc/RESULTS.md)) |
| Against "LLM alone" and "LLM + web search" | First run, 12 questions: the models' citations are on the right page 38% (alone) and 56% (web) of the time against 100% for the server (partly by construction); answering the gold questions is not separable (5, 3 and 4 of 12) ([section 2i](Doc/RESULTS.md)) |
| Claim-support hint | `record_finding` returns a `support` hint (numbers in the claim missing from the quote, low word overlap). A heuristic with no labelled accuracy; it never changes `verified` |
| Human-reviewed gold and multi-step questions | Not done (agent-drafted). A 30-question review pack and scorer are ready: `evals/gold/REVIEW_30.md`, `scripts/score_review.py` |

## Status

| Phase | Name | State |
| ----- | ---- | ----- |
| 0 | Foundations (uv, config, logging, lint, tests) | Done |
| 1 | Corpus (frozen eval corpus, manifest) | Done |
| 2 | Gold eval set and runner | Done |
| 3 | Parse and chunk | Done |
| 4 | Embed, store, vector baseline | Done (Qdrant embedded mode; Docker server mode not yet tested) |
| 5 | Hybrid search and reranking | Done |
| 6 | LangGraph retrieve-and-verify loop | Done (null result: loop not significantly better; see Doc/RESULTS.md) |
| 7 | Grounding and citation verification | Done (validity 165/165; tamper control 66/66 caught) |
| 8 | FastAPI layer | Done (`scripts/serve_api.py`; 26 API tests in `tests/test_api.py`) |
| 9 | MCP server | Done: stdio, token-protected HTTP, and OAuth 2.1 mode for web connectors (Doc/MCP.md, ADR 006). Tested locally with a 9-step smoke flow; not yet tried from Claude clients or claude.ai itself |
| 10 | Async ingestion and notes memory | Done, on SQLite not Postgres (ADR 004): idempotent job queue with retries and approval pause, FTS notes. Not yet wired to a live ingest worker |
| 11 | Hardening and delivery (CI, Docker) | Partly done: CI workflow, eval regression gate, Dockerfile (image never built; daemon was off) |
| 12 | Latest-updates feed | Works against live arXiv (a 3-paper run added 3, the rerun added 0, frozen manifest untouched; ADR 005). Live papers are chunked and indexed into a separate collection (`scripts/index_live.py`) and searchable through `search_live` and `POST /search/live`, with verified quotes. HF papers, blogs and GitHub issues not built |
| 13 | Decision-support evals | Pilot only: 10 agent-drafted questions and a scorer, no scores reported (needs human-written checklists) |
| 14 | Research harness | Done: session ledger, verification gate, web snapshots, 11 MCP tools, multi-step eval set and scorer. Two experiments show no benefit, and a gate-result claim was corrected (ADR 007, Doc/RESEARCH.md, RESULTS 2f and 2g) |

## Proven vs not proven

**Proven, with the evidence in this repo:**

- **Citation validity 165 of 165** on the 33 gold-v1 questions (hybrid + rerank, 165 evidence records). This is expected by construction, because evidence is copied from chunk text; it is a regression guard, not a quality claim.
- **Tamper control: 66 of 66 corrupted records caught** (altered quote, wrong chunk hash, wrong PDF hash). The verifier can fail.
- **Prompt-injection suite passes** (12 adversarial chunks). It tests the prompt framing and the absence of tool paths. It does not prove a real 3B model resists every attack.
- **Tests and static checks pass, and CI is green on GitHub:** 803 offline tests, ruff and pyright clean locally, and the GitHub Actions workflow succeeded on every recent push ([.github/workflows/ci.yml](.github/workflows/ci.yml)); it also self-tests the regression gate.
- **OAuth 2.1 flow works locally (now with refresh-token reuse detection that revokes the token family, and an opt-in trusted proxy header for the lockout):** a 9-step smoke flow (discovery, 401 without a token, client registration, PKCE, consent, token, MCP call, refresh rotation, two refusals) passes against a live local server ([scripts/oauth_smoke.py](scripts/oauth_smoke.py); ADR 006).
- **Reproducibility of the build:** re-running fetch and chunking changes nothing (0 downloaded, 100 skipped; byte-identical manifest).

**Not proven:**

- **The Docker image build.** The Dockerfile exists, but the image has never been built (the Docker daemon was unavailable).
- **Docker/Qdrant server mode.** Only embedded Qdrant has been exercised.
- **A connection from claude.ai.** The OAuth flow is tested with a client written for this project. Whether claude.ai accepts the metadata, registration response and token format is unverified.
- **Connection from Claude Desktop or Claude Code.** The stdio setup is documented in [Doc/MCP.md](Doc/MCP.md) but has not been tried from those clients here.
- **A scheduled live run.** `scripts/live_cycle.py` does fetch + index + stamp in one command and running servers reload the live index when the stamp changes ([Doc/LIVE.md](Doc/LIVE.md), includes a `schtasks` example), but nothing is scheduled on this machine yet, and retrieval quality on live papers has no eval. Embedded Qdrant allows one process, so a scheduled index step fails while a server holds the lock.
- **Human review of the gold sets.** Gold-v1 and gold-v2 are agent-drafted and agent-audited.
- **Decision-support scores.** Phase 13 is a pilot with no scores; it needs human-written pitfall checklists.
- **How well chunk-2 serves appendix questions beyond a small check.** Measured only on 14 agent-drafted questions (Doc/RESULTS.md, section 2e); the main gold-v2 set has none.
- **Whether the session memory helps.** Two experiments (single questions, then 5 multi-turn threads, 42 runs in all) found no token or coverage benefit; the gate showed no effect either once a matcher bug was fixed (Doc/RESULTS.md 2f and 2g). Small n, Haiku only, agent-drafted questions.
- **Web sources in the harness.** Fetching works against one real arXiv page and in offline tests; it has not been exercised on a wide range of real sites. A DNS-rebinding gap is documented in `research/sources.py`.
- **Answer quality.** No answers are generated, so none is measured.

## Quickstart

This project uses [uv](https://docs.astral.sh/uv/) only. Do not use `pip`. Python version is in `.python-version`.

```bash
uv sync                                   # install dependencies from uv.lock
cp .env.example .env                      # copy the settings template (edit if needed)
uv run python scripts/fetch_papers.py    # download the frozen corpus (about 5 minutes)
uv run python scripts/build_chunks.py     # parse and chunk the PDFs (chunk-2)
uv run python scripts/index_chunks.py     # embed the chunks into the local vector index
uv run pytest -q                          # run the tests (offline)
uv run ruff check .                       # lint
```

The fetch takes about 5 minutes because arXiv asks clients to wait 3 seconds between requests. Re-running any of these scripts is safe and changes nothing once its output exists.

PDFs are written to `data/`, which is git-ignored. Only `data/corpus_manifest.json` is committed, so anyone can check that their downloads match the hashes.

### Run the evals

```bash
uv run python scripts/run_eval.py --retriever hybrid-rerank --gold evals/gold/gold_v2.json --level passage --split test
uv run python scripts/regression_gate.py --run <new_run_folder>   # fails if the run is below the published baseline
```

Run folders with manifests are in `evals/published/`. The eval needs the real corpus and local models, so it is not run in CI.

### Serve the API

```bash
uv run python scripts/serve_api.py       # HTTP: GET /health, GET /papers, POST /search
```

### Serve MCP

```bash
uv run python scripts/serve_mcp.py       # MCP over stdio, for Claude Code or Claude Desktop
```

Registration steps for Claude Code and Claude Desktop, the HTTP and OAuth modes for claude.ai connectors, and the tool reference are in **[Doc/MCP.md](Doc/MCP.md)**.

Both the API and the MCP server return verbatim quotes with page, PDF hash and a `verified` flag, never a generated answer. Both run the same CPU-only hybrid + rerank retriever that the eval table measures (`service/factory.py`, no LLM in the path).

## Repo layout

```
ResearchAgent-LG/
├── pyproject.toml              # dependencies and tool settings
├── Dockerfile, docker-compose.yml  # written, image not yet built; Qdrant server mode untested
├── Doc/
│   ├── ARCHITECTURE.md         # the system as built, with diagram
│   ├── PLAN.md                 # the project plan and roadmap
│   ├── RESULTS.md              # results ledger with limits
│   ├── RESEARCH.md             # how to use the research harness (MCP session tools)
│   ├── MCP.md                  # MCP tools, client setup, HTTP and OAuth modes
│   ├── LIVE.md                 # live corpus: fetch, index, scheduling
│   ├── learn/                  # guided diagram tour, eleven chapters (open index.html)
│   └── decisions/              # ADRs 001 to 007
├── src/research_agent/
│   ├── config.py               # settings loaded from env and .env
│   ├── schemas.py              # shared data shapes (Paper, Chunk, Evidence)
│   ├── ingestion/              # arXiv client, PDF download, parse, chunk, seed list
│   ├── retrieval/              # BM25, vector store, fusion, cross-encoder rerank
│   ├── models/                 # embedder and local LLM wrappers
│   ├── graph/                  # LangGraph verify loop, grader, evidence, untrusted-text fencing
│   ├── provenance/             # hashing, corpus manifest, citation verifier, quote matcher
│   ├── service/                # ResearchService: the single search facade used by both edges
│   ├── api/                    # FastAPI app (thin edge)
│   ├── mcp_server/             # MCP tools, HTTP transport, OAuth provider and consent page (thin edge)
│   ├── research/               # research harness: session ledger, verification gate, web snapshots, brief, claim-support hint
│   ├── memory/                 # user notes in SQLite (FTS5), kept apart from papers
│   ├── jobs/                   # SQLite job queue and worker
│   ├── live/                   # live corpus feed and digest, kept apart from the frozen corpus
│   ├── evals/                  # gold schema, metrics, matching, runner, decision pilot, baseline and research scorers
│   └── observability/          # structured logging
├── scripts/                    # runnable entry points (fetch, build, index, eval, serve, score, check, gate)
├── evals/
│   ├── gold/                   # gold-v1 and gold-v2 sets, audit notes, spot-check list, review pack (REVIEW_30.md)
│   ├── published/              # one folder per eval run, with manifest and metrics (53 runs)
│   ├── grader/                 # grader model comparison reports
│   ├── decision/               # decision-support pilot questions
│   ├── baselines/              # LLM alone vs LLM + web search vs our server (n=12)
│   ├── research/               # research-harness questions, threads, experiment-v0 and experiment-v1 results
│   ├── citations/              # citation-validity report
│   └── runs/                   # raw run folders (manifests, metrics)
├── tests/                      # pytest suite (offline, no GPU)
├── .github/workflows/ci.yml    # lint, format, type check, tests, gate self-test
└── data/                       # PDFs, chunks, indexes, databases (git-ignored)
```

## Design principles

- **Eval-driven.** The eval set and runner come before retrieval code. A change stays only if the metrics say it helps, and a null result is reported as one.
- **Provenance everywhere.** Each record carries its source id, content hash, version and page, so any claim can be traced to a PDF page.
- **Reproducible.** Pinned dependencies, a corpus manifest with hashes, and a run manifest for every evaluation.
- **Frozen vs live.** The eval corpus never changes; newer papers go to a separate live corpus, so scores never mix the two ([ADR 001](Doc/decisions/001-frozen-vs-live-corpus.md), [ADR 005](Doc/decisions/005-live-corpus.md)).
- **Thin edges, fat core.** The MCP and API layers hold no logic. Everything lives in the core package.
- **Untrusted content.** Text from papers and the web is treated as data, never as instructions. Prompt-injection tests are part of the suite.

## Decision records

- [001: Frozen eval corpus and live corpus](Doc/decisions/001-frozen-vs-live-corpus.md)
- [002: Parsing and chunking](Doc/decisions/002-chunking.md)
- [003: Embeddings, reranker, fusion and vector store](Doc/decisions/003-embeddings-reranker-and-fusion.md)
- [004: SQLite, not Postgres](Doc/decisions/004-sqlite-not-postgres.md)
- [005: Live corpus for recent papers](Doc/decisions/005-live-corpus.md)
- [006: OAuth for web connectors](Doc/decisions/006-oauth-for-web-connectors.md)
- [007: Research harness, not a competing agent](Doc/decisions/007-research-harness.md)

## More

- [Doc/ARCHITECTURE.md](Doc/ARCHITECTURE.md): the system as built, module map and what it deliberately does not do.
- [Doc/RESULTS.md](Doc/RESULTS.md): every number, with its limits.
- [Doc/MCP.md](Doc/MCP.md): MCP tools and how to connect clients.
- [Doc/learn/index.html](Doc/learn/index.html): a guided, diagram-based tour of the project in eleven chapters, the last of which is [Doc/learn/11-research-harness-and-honest-results.html](Doc/learn/11-research-harness-and-honest-results.html).
- [Doc/PLAN.md](Doc/PLAN.md): the original plan and roadmap.
