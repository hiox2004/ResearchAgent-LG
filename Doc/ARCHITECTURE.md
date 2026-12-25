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

    EP["Evidence pack<br/>graph/evidence.py<br/>verbatim quotes, chunk hash, PDF hash"] --> CV["Citation verifier<br/>provenance/citation_verifier.py<br/>re-checks quote, chunk, PDF hashes"]
    CV --> SVC["ResearchService<br/>service/core.py, service/factory.py"]

    SVC --> API["FastAPI<br/>api/app.py, scripts/serve_api.py"]
    SVC --> MCP["MCP server<br/>mcp_server/server.py, scripts/serve_mcp.py"]
    MCP --> STDIO["stdio transport"]
    MCP --> HTTP["HTTP transport<br/>mcp_server/http.py<br/>static bearer token"]
    MCP --> OAUTH["OAuth 2.1 mode<br/>mcp_server/oauth_provider.py, consent.py"]

    subgraph SIDE["Side systems"]
        direction TB
        N[("Notes, SQLite FTS5<br/>data/notes.sqlite3<br/>memory/notes.py")]
        J[("Job queue, SQLite<br/>data/jobs.sqlite3<br/>jobs/store.py, jobs/worker.py")]
        LIVE["Live corpus, separate from frozen<br/>data/live/ live/feed.py, live/digest.py<br/>scripts/update_live.py"]
        EVAL["Eval harness<br/>gold-v2 (evals/gold/)<br/>evals/runner.py, metrics.py<br/>scripts/run_eval.py"]
        STAT["Paired bootstrap<br/>scripts/compare_runs.py"]
        GATE["Regression gate<br/>scripts/regression_gate.py"]
        CI["CI: ruff, pyright, pytest,<br/>gate self-test<br/>.github/workflows/ci.yml"]
        EVAL --> STAT
        EVAL --> GATE
        GATE --> CI
    end

    MCP -. "save_note, recall_notes" .-> N
    MCP -. "whats_new" .-> LIVE
    J -. "not yet wired to an ingest worker" .- LIVE
    EVAL -. "scores frozen corpus only" .-> RET
```

Reading the diagram:

- The **frozen eval corpus** (`eval-snapshot-v1`, 100 papers, `data/corpus_manifest.json`) is the only corpus that the service search and the eval numbers use. The **live corpus** (`data/live/`) is stored separately and never scores the frozen gold set (ADR 001, ADR 005).
- The **default service path** is CPU-only hybrid + cross-encoder rerank, with no LLM (`service/factory.py`). The verify loop is an eval-measured option that needs Ollama.
- **Answers are not generated.** The service returns verbatim quotes with provenance; the chat client writes any answer.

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
| Evidence pack | Builds evidence records from chunks, copies quotes verbatim | `src/research_agent/graph/evidence.py` |
| Citation verifier | Re-checks chunk, identity, quote, chunk hash, PDF hash | `src/research_agent/provenance/citation_verifier.py` |
| Service | The single search facade used by both edges | `src/research_agent/service/core.py`, `factory.py` |
| HTTP API | FastAPI routes: health, papers, search | `src/research_agent/api/app.py`, `scripts/serve_api.py` |
| MCP tools | `search_papers`, `list_corpus`, `save_note`, `recall_notes`, `whats_new` | `src/research_agent/mcp_server/server.py`, `scripts/serve_mcp.py` |
| MCP HTTP and OAuth | Token gate, OAuth 2.1 authorization server, consent page | `src/research_agent/mcp_server/http.py`, `oauth_provider.py`, `consent.py` |
| Notes memory | User notes in SQLite with FTS5, never indexed with papers | `src/research_agent/memory/notes.py` |
| Job queue | Idempotent SQLite queue with atomic claim and retries | `src/research_agent/jobs/store.py`, `worker.py` |
| Live feed | arXiv feed into the live corpus, digest without an LLM | `src/research_agent/live/feed.py`, `digest.py`, `scripts/update_live.py` |
| Eval gold and runner | Gold schema, quote check, matching, metrics, runner | `src/research_agent/evals/gold.py`, `quote_check.py`, `matching.py`, `metrics.py`, `runner.py` |
| Eval gold build | Agent-drafted gold, audit scripts | `scripts/build_gold.py`, `src/research_agent/evals/gold_build.py`, `evals/gold/AUDIT_v2.md` |
| Decision-support pilot | Pilot questions and scorer (no scores reported) | `src/research_agent/evals/decision.py`, `scripts/score_decision.py`, `evals/decision/questions.json` |
| Regression gate | Fails a run that scores below a published baseline | `scripts/regression_gate.py` |
| Logging | Structured key=value and JSON logs | `src/research_agent/observability/logs.py` |

## Design decisions

Each decision has an ADR in `Doc/decisions/`:

- [ADR 001: Frozen eval corpus and live corpus](decisions/001-frozen-vs-live-corpus.md). Eval metrics never drift with the data.
- [ADR 002: Parsing and chunking](decisions/002-chunking.md). Page-bounded chunks; `chunk-2` keeps appendices and post-references sections.
- [ADR 003: Embeddings, reranker, fusion and vector store](decisions/003-embeddings-reranker-and-fusion.md). fastembed on CPU, embedded Qdrant, RRF fusion, cross-encoder rerank.
- [ADR 004: SQLite, not Postgres](decisions/004-sqlite-not-postgres.md). Notes and job queue on SQLite with WAL and atomic claims.
- [ADR 005: Live corpus for recent papers](decisions/005-live-corpus.md). Separate storage under `data/live/`, never used to score the frozen set.
- [ADR 006: OAuth for web connectors](decisions/006-oauth-for-web-connectors.md). Single-owner OAuth 2.1 server with PKCE and passphrase consent.

Other choices recorded in the code and in [RESULTS.md](RESULTS.md): the verify loop is kept as a measured option rather than the default, because it has no recall gain and its ranking gain did not replicate across splits (RESULTS 2d); the default service has no LLM, so it stays fast and CPU-only.

## What the system deliberately does not do

- **No generated answers.** Search returns verbatim quotes with page, PDF hash and a `verified` flag. The client model writes any report and must cite these quotes.
- **No LLM in the default service path.** The API and MCP server run the CPU-only hybrid + rerank retriever. The verify loop needs Ollama and is only used in evals.
- **No cloud.** Embeddings, reranker, grader, vector store and database are local. The only network use is arXiv fetching (scripts and live feed) and, for web clients, a tunnel that the owner starts by hand.
- **No mixing of corpora in scores.** Live papers never enter the frozen gold metrics.
- **No untrusted text as instructions.** Retrieved paper text is fenced as data and never triggers tool calls.
- **No multi-user accounts.** OAuth is for a single owner; there is no user table.
- **No Postgres, Redis or Langfuse server** in the current build (see ADR 004 and PLAN.md for the original plan).
