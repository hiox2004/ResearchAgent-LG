# Architecture (as built)

This describes the system as it exists in the repository today. The original design is in [PLAN.md](PLAN.md); where the two differ, this file wins. Numbers come from [RESULTS.md](RESULTS.md) and are not repeated here.

## Overview

```mermaid
flowchart LR
    subgraph ING["Ingestion (offline, scripts/)"]
        direction TB
        A["arXiv API<br/>ingestion/arxiv_client.py"] --> B["PDF download<br/>ingestion/downloader.py"]
        B --> C["Corpus manifest<br/>data/corpus_manifest.json<br/>provenance/corpus_manifest.py"]
        C --> D["Parse (PyMuPDF)<br/>ingestion/parse.py, pdf_text.py"]
        D --> E["Chunk-2<br/>ingestion/chunking.py<br/>ingestion/build_chunks.py"]
        E --> F["Embeddings bge-small (CPU)<br/>models/embeddings.py"]
        F --> G[("Qdrant embedded<br/>data/qdrant<br/>retrieval/vector.py, indexing.py")]
        E --> H[("BM25 in memory<br/>retrieval/bm25.py")]
    end

    subgraph RET["Retrieval (online)"]
        direction TB
        Q["Question"] --> R1["Vector search"]
        Q --> R2["BM25 search"]
        G --> R1
        H --> R2
        R1 --> RRF["Hybrid, reciprocal rank fusion<br/>retrieval/fusion.py"]
        R2 --> RRF
        RRF --> RR["Cross-encoder rerank, top 20 to 5<br/>retrieval/rerank.py"]
        RR --> LOOP{"Optional verify loop<br/>LangGraph, graph/build.py<br/>local Qwen2.5 3B grader"}
        LOOP -- "eval option, off in service" --> EP
        RR -- "default service path" --> EP
        LOOP -- "retrieve, grade, rewrite (max 2)" --> RRF
    end

    EP["Evidence pack<br/>graph/evidence.py<br/>verbatim quotes, chunk hash, PDF hash<br/>quote_ok: page-checked quote pick"] --> CV["Citation verifier<br/>provenance/citation_verifier.py<br/>re-checks quote, chunk, PDF hashes"]
    CV --> SVC["ResearchService<br/>service/core.py, service/factory.py"]

    SVC --> API["FastAPI<br/>api/app.py, scripts/serve_api.py"]
    SVC --> MCP["MCP server<br/>mcp_server/server.py, scripts/serve_mcp.py"]
    MCP --> STDIO["stdio transport"]
    MCP --> HTTP["HTTP transport<br/>mcp_server/http.py<br/>static bearer token"]
    MCP --> OAUTH["OAuth 2.1 mode<br/>mcp_server/oauth_provider.py, consent.py"]

    subgraph SIDE["Side systems"]
        direction TB
        N[("Notes, SQLite FTS5<br/>data/notes.db<br/>memory/notes.py")]
        J[("Job queue, SQLite (path given by the caller)<br/>jobs/store.py, jobs/worker.py")]
        LIVE["Live corpus, separate from frozen<br/>data/live/ live/feed.py, live/digest.py<br/>scripts/update_live.py"]
        EVAL["Eval harness<br/>gold-v2 (evals/gold/)<br/>evals/runner.py, metrics.py<br/>scripts/run_eval.py"]
        STAT["Paired bootstrap<br/>scripts/compare_runs.py"]
        GATE["Regression gate<br/>scripts/regression_gate.py"]
        CI["CI: ruff, pyright, pytest,<br/>gate self-test<br/>.github/workflows/ci.yml"]
        EVAL --> STAT
        EVAL --> GATE
        GATE --> CI
    end

    subgraph RES["Research harness, not in Qdrant (ADR 007, research/)"]
        direction TB
        LED[("Ledger, SQLite<br/>data/research.db<br/>research/ledger.py")]
        WEB[("Web snapshots<br/>data/web/HASH.txt<br/>research/sources.py")]
        RT["11 research MCP tools<br/>research/tools.py"] --> LED
        RT --> SRC["Sources, SSRF guards<br/>research/sources.py"]
        RT --> VER["Verify gate<br/>research/verify.py"]
        RT --> BRF["Brief, report, usage<br/>research/brief.py, usage.py"]
        RT --> CS["Claim-support hint<br/>research/claim_support.py"]
        SRC --> WEB
        VER --> WEB
    end

    MCP -. "save_note, recall_notes" .-> N
    MCP -. "whats_new" .-> LIVE
    MCP -. "research tools" .-> RT
    VER -. "PDF page check for quote selection" .-> EP
    J -. "not yet wired to an ingest worker" .- LIVE
    EVAL -. "scores frozen corpus only" .-> RET
```

Reading the diagram:

- The **frozen eval corpus** (`eval-snapshot-v1`, 100 papers, `data/corpus_manifest.json`) is the only corpus that the service search and the eval numbers use. The **live corpus** (`data/live/`) is stored separately and never scores the frozen gold set (ADR 001, ADR 005).
- The **default service path** is CPU-only hybrid + cross-encoder rerank, with no LLM (`service/factory.py`). The verify loop is an eval-measured option that needs Ollama.
- **Answers are not generated.** The service returns verbatim quotes with provenance; the chat client writes any answer.
- The **research harness** (ADR 007) keeps its ledger in `data/research.db` (SQLite) and its web snapshots in `data/web/`. Neither is in Qdrant, and the research tools never query the vector index, so they work while the embedded Qdrant lock is held. Paper quotes are checked against the PDF pages found through the frozen or live manifest.
- **Quote selection in the service** (`graph/evidence.py`, `select_quote`): when a `quote_ok` check is given, the evidence pack returns the best-ranked run of whole sentences that is really on the cited PDF page. `service/factory.py` passes the check built by `research/verify.py` (`make_quote_checker`), so a search quote passes the same page check the research gate uses. If no candidate passes, the unchecked best pick is returned, and the gate reports it later.

## Module map

| Module | Responsibility | Key file |
| --- | --- | --- |
| Settings | One settings object from env and `.env`; paths anchored to the repo | `src/research_agent/config.py` |
| Shared shapes | Pydantic models for papers, chunks, evidence | `src/research_agent/schemas.py` |
| Corpus fetch | arXiv client, PDF download with hash, frozen seed list | `src/research_agent/ingestion/arxiv_client.py`, `downloader.py`, `seeds.py`, `build_corpus.py` |
| Parse | PyMuPDF text blocks, heading detection (`parse-1`) | `src/research_agent/ingestion/parse.py`, `pdf_text.py` |
| Chunk | Page-bounded chunks, reference handling (`chunk-2`) | `src/research_agent/ingestion/chunking.py`, `build_chunks.py` |
| Parse inspection | Flags papers with poor parses | `src/research_agent/ingestion/inspect_parse.py` |
| Manifest and hashes | Corpus manifest, run manifest, git and corpus hash | `src/research_agent/provenance/corpus_manifest.py`, `manifest.py` |
| Embeddings | fastembed bge-small wrapper (CPU), deterministic test embedder | `src/research_agent/models/embeddings.py` |
| Vector store | Qdrant embedded or server, collection named by model and chunker | `src/research_agent/retrieval/vector.py`, `indexing.py` |
| Lexical search | BM25 via bm25s, built in memory | `src/research_agent/retrieval/bm25.py` |
| Fusion | Reciprocal rank fusion, constant 60, fetch 20 | `src/research_agent/retrieval/fusion.py` |
| Rerank | Cross-encoder (MiniLM) on the top candidates | `src/research_agent/retrieval/rerank.py` |
| Verify loop | LangGraph retrieve, grade, rewrite, cap of 2 rewrites | `src/research_agent/graph/build.py`, `nodes.py`, `state.py` |
| Grader | Local LLM relevance check, Ollama client | `src/research_agent/graph/grading.py`, `src/research_agent/models/llm.py` |
| Untrusted text | Fences retrieved text as data, neutralises tag breakouts | `src/research_agent/graph/untrusted.py` |
| Tracing | Per-node trace records linked by request id | `src/research_agent/graph/tracing.py` |
| Evidence pack | Builds evidence records from chunks, copies quotes verbatim; `select_quote` prefers runs that pass `quote_ok` (the PDF-page check) when one is given | `src/research_agent/graph/evidence.py` |
| Citation verifier | Re-checks chunk, identity, quote, chunk hash, PDF hash | `src/research_agent/provenance/citation_verifier.py` |
| Quote matcher | `normalize`, `contains` (tolerates hyphen and space differences), `MIN_QUOTE_CHARS` = 20. Shared by the gate, the gold checker and the ledger | `src/research_agent/provenance/quote_match.py` |
| Service | The single search facade used by both edges; `factory.py` passes the PDF-page check (`quote_ok`) into the evidence pack | `src/research_agent/service/core.py`, `factory.py` |
| HTTP API | FastAPI routes: health, papers, search | `src/research_agent/api/app.py`, `scripts/serve_api.py` |
| MCP tools | 17 tools: `search_papers`, `search_live`, `list_corpus`, `save_note`, `recall_notes`, `whats_new` in `server.py`, plus the 11 research tools (`open_session` to `session_stats`) and the `research_protocol` prompt | `src/research_agent/mcp_server/server.py`, `src/research_agent/research/tools.py`, `scripts/serve_mcp.py` |
| MCP HTTP and OAuth | Token gate, OAuth 2.1 authorization server, consent page | `src/research_agent/mcp_server/http.py`, `oauth_provider.py`, `consent.py` |
| Notes memory | User notes in SQLite with FTS5, never indexed with papers | `src/research_agent/memory/notes.py` |
| Job queue | Idempotent SQLite queue with atomic claim and retries | `src/research_agent/jobs/store.py`, `worker.py` |
| Live feed | arXiv feed into the live corpus, digest without an LLM | `src/research_agent/live/feed.py`, `digest.py`, `scripts/update_live.py` |
| Eval gold and runner | Gold schema, quote check, matching, metrics, runner | `src/research_agent/evals/gold.py`, `quote_check.py`, `matching.py`, `metrics.py`, `runner.py` |
| Eval gold build | Agent-drafted gold, audit scripts | `scripts/build_gold.py`, `src/research_agent/evals/gold_build.py`, `evals/gold/AUDIT_v2.md` |
| Decision-support pilot | Pilot questions and scorer (no scores reported) | `src/research_agent/evals/decision.py`, `scripts/score_decision.py`, `evals/decision/questions.json` |
| Research ledger | Sessions, sources, findings, open questions and per-tool output sizes in SQLite (WAL). Findings dedupe on the normalized quote; search uses FTS5 with a LIKE fallback | `src/research_agent/research/ledger.py`, `models.py` (shared shapes and size limits) |
| Research sources | `register_paper` (corpus manifests) and `register_web` (fetch, text snapshot, hash). SSRF guards: https on port 443 only, no credentials, every resolved address public, redirects re-checked, 2 MB, 10 s. DNS rebinding is not closed | `src/research_agent/research/sources.py` |
| Verification gate | `verify_finding` sets `verified` only if the quote is on the stored PDF page (paper) or in the snapshot text (web). `make_quote_checker` gives the same page check to the service | `src/research_agent/research/verify.py` |
| Brief and report | `build_brief` fills a token budget with verified findings (goal, open questions, supported, contested, ruled out); `build_report` writes a markdown skeleton of verified supported findings. Both sanitize echoed text | `src/research_agent/research/brief.py` |
| Output-size accounting | `estimate_out_chars` (JSON length) per reply; `summarize_usage` (characters / 4, per verified finding), always with the "output size only" note | `src/research_agent/research/usage.py` |
| Claim-support hint | `check_support`: numbers in the claim missing from the quote, and word overlap below 0.2. Returned as `support` by `record_finding`; never changes `verified` | `src/research_agent/research/claim_support.py` |
| Regression gate | Fails a run that scores below a published baseline | `scripts/regression_gate.py` |
| Baseline scoring | Service vs LLM alone vs LLM with web search, scored by citation (page check, any-page check, in-corpus), paired by question, with a bootstrap CI | `src/research_agent/evals/baseline_score.py`, `research_score.py`, `scripts/score_baselines.py` |
| Thread and quote scoring | Pre-registered multi-turn thread rules; re-checks every quote the real service returns against the gate | `scripts/score_threads.py`, `scripts/check_returned_quotes.py` |
| Claim-support measurement | Runs the claim-support hint on the recorded findings of experiment v0 and prints what it flags. Reads files only | `scripts/measure_claim_support.py` |
| Review pack and scoring | Writes the 30-question human review file; counts ticked verdicts with a Wilson 95% interval | `scripts/make_review_pack.py`, `scripts/score_review.py`, `src/research_agent/evals/review_score.py` |
| Logging | Structured key=value and JSON logs | `src/research_agent/observability/logs.py` |

## Design decisions

Each decision has an ADR in `Doc/decisions/`:

- [ADR 001: Frozen eval corpus and live corpus](decisions/001-frozen-vs-live-corpus.md). Eval metrics never drift with the data.
- [ADR 002: Parsing and chunking](decisions/002-chunking.md). Page-bounded chunks; `chunk-2` keeps appendices and post-references sections.
- [ADR 003: Embeddings, reranker, fusion and vector store](decisions/003-embeddings-reranker-and-fusion.md). fastembed on CPU, embedded Qdrant, RRF fusion, cross-encoder rerank.
- [ADR 004: SQLite, not Postgres](decisions/004-sqlite-not-postgres.md). Notes and job queue on SQLite with WAL and atomic claims.
- [ADR 005: Live corpus for recent papers](decisions/005-live-corpus.md). Separate storage under `data/live/`, never used to score the frozen set.
- [ADR 006: OAuth for web connectors](decisions/006-oauth-for-web-connectors.md). Single-owner OAuth 2.1 server with PKCE and passphrase consent.
- [ADR 007: Research harness](decisions/007-research-harness.md). A session ledger, a verification gate and output-size accounting for Claude's own research; the server makes no model calls. Two experiments found no measured token benefit (RESULTS 2f, 2g).

Other choices recorded in the code and in [RESULTS.md](RESULTS.md): the verify loop is kept as a measured option rather than the default, because it has no recall gain and its ranking gain did not replicate across splits (RESULTS 2d); the default service has no LLM, so it stays fast and CPU-only.

## What the system deliberately does not do

- **No generated answers.** Search returns verbatim quotes with page, PDF hash and a `verified` flag. The client model writes any report and must cite these quotes.
- **The research harness does not write answers.** `session_report` builds a markdown skeleton from verified, supported findings. The client model writes any prose.
- **The gate checks that a quote is on the page, not that it supports the claim.** A verified finding means the quote is in the source. Whether the quote backs the claim is only a heuristic hint (`support` in `record_finding`), and it never changes `verified`. A claim can still be wrong with a verified quote.
- **The memory and token-saving benefit is not shown.** Two experiments (RESULTS 2f and 2g, ADR 007) found no benefit, and the multi-turn run used more tokens. The research token numbers are output sizes (characters / 4), not billing tokens.
- **No LLM in the default service path.** The API and MCP server run the CPU-only hybrid + rerank retriever. The verify loop needs Ollama and is only used in evals.
- **No cloud.** Embeddings, reranker, grader, vector store and database are local. Network use is arXiv fetching (scripts and live feed), `register_source` fetching public https pages that the model names (guarded, see `research/sources.py`), and, for web clients, a tunnel that the owner starts by hand.
- **No mixing of corpora in scores.** Live papers never enter the frozen gold metrics.
- **No untrusted text as instructions.** Retrieved paper text is fenced as data and never triggers tool calls.
- **No multi-user accounts.** OAuth is for a single owner; there is no user table.
- **No Postgres, Redis or Langfuse server** in the current build (see ADR 004 and PLAN.md for the original plan).
