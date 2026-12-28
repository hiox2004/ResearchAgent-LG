# ResearchAgent-LG: Project Plan

An MCP-served research assistant over ML/AI papers and tech updates, built on RAG + LangGraph, designed to be **measurable, traceable and reproducible** from day one.

- **Status:** All phases 0-14 have code (14 = research harness, ADR 007). Measured and documented: gold-v2 held-out results, chunk-2 re-measurement, verify-loop replication (no proven benefit), appendix set. Research harness: built and smoke-tested; two experiments (Doc/RESULTS.md 2f single questions, 2g multi-turn threads) found no proven benefit; the gate result first reported in 2g was corrected after review (quote-matcher bug). Unproven: Docker image build (daemon unavailable), claude.ai connector, live arXiv feed run, human review of gold-v2, decision-support scores. Baselines vs LLM alone and LLM + web search: first run in Doc/RESULTS.md 2i, one run per arm at n=12 (Haiku only; the server's citation score is partly true by construction). Human review pack for 30 gold-v2 questions is ready (evals/gold/REVIEW_30.md) and unfilled; it awaits the user's review. See README and Doc/RESULTS.md.
- **License:** not chosen. The repo has no LICENSE file; the choice is the user's decision.
- **Budget:** Zero. Local models only (4 GB VRAM), free-tier APIs optional.
- **Last updated:** 2026-12-28

---

## 1. Goals

1. Ask a research question from a chat client (Claude Code / Claude Desktop) and get a report whose every claim cites a real, verifiable passage.
2. Build a personal knowledge base of ML/AI papers (arXiv) and, later, recent updates (lab blogs, new papers).
3. Practice market-standard skills: RAG, LangGraph, MCP, FastAPI, vector DBs, Docker, CI, observability, evals.
4. Produce a portfolio-grade result: a README with a **results table** showing what each change did to quality.

### Non-goals

- Multi-user scale or a production SaaS.
- A fully autonomous "deep research" mode (a 3B model can't plan or write at that quality; the chat client's model does that).
- Paid APIs or paid infrastructure.

### Positioning

**Priority:** portfolio piece first, useful daily tool second. Measurement comes before breadth.

**What it is:** an evidence-and-verification tool for engineering research decisions: find current approaches to a problem, compare options, choose a stack, and surface the pitfalls people usually miss. The chat client's model plans and writes; this project supplies evidence the client cannot get or cannot verify on its own.

**What it is not:** a better general researcher than a strong chat model with web search. We do not claim that. We claim, and must prove with numbers, three narrower things:

1. Citations are mechanically verified (quote exists on the cited page of a hashed PDF).
2. It reaches sources a plain model cannot: the user's ingested material, saved notes, and project context.
3. Every result is reproducible and measured against baselines.

**Baselines in the results table:** "LLM alone" and "LLM + web search" are rows next to our retrievers, run on the same gold questions. LLM alone can only be scored on citation validity and answer correctness (it retrieves nothing). LLM + web search can also be scored on which sources it cites against the gold sources. If we do not beat them on the metrics where we claim an edge, the README says so.

**Gotchas live outside papers.** Pitfalls are mostly found in docs, release notes, GitHub issues and engineering postmortems, not arXiv. Evidence packs therefore carry a **source type** (paper, docs, issue, blog, benchmark) and a **date**, so the answering model can weigh a paper's claim against recent failure reports.

---

## 2. Guiding principles

| Principle                         | What it means in practice                                                                                                        |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| **Eval-driven development** | The eval set and runner exist before retrieval code. Every change is accepted or rejected by the metrics table.                  |
| **Provenance everywhere**   | Every chunk carries document id, content hash, page, section, parser/chunker/embedding versions. Any claim traces to a PDF page. |
| **Observable by default**   | Structured logs, request ids, per-node traces from the first graph.                                                              |
| **Reproducible**            | Pinned deps, temperature 0 for graders, corpus manifest, run manifest per eval.                                                  |
| **Untrusted content**       | Retrieved text is data, never instructions. Prompt-injection tests are part of the suite.                                        |
| **Thin edges, fat core**    | MCP and API layers hold no logic. All behavior lives in the core package, so any front end can be added later.                   |
| **Small steps**             | Each phase ends with a checkpoint you can run and explain.                                                                       |

---

## 3. Architecture

### 3.1 Layers

```
CLIENT      Claude Desktop / Claude Code / MCP Inspector   (planning + final writing)
              | MCP (Streamable HTTP, localhost)
MCP LAYER   FastMCP: search_evidence, ingest_source, ingest_status,
              list_sources, get_source, save_note, recall_notes
              | HTTP
API LAYER   FastAPI + Pydantic: routes, job queue, config, request ids
              |
GRAPHS      Retrieve-and-verify (LangGraph)    Ingestion (LangGraph + worker)
              |
MODELS      Local LLM 3B Q4 (Ollama, GPU): grade / route / rewrite
            Embeddings bge-small (CPU)   Reranker cross-encoder (CPU)
            Optional free-tier API behind the same interface
              |
STORAGE     Qdrant (chunks)  Postgres (jobs, notes, checkpoints, metadata)  Redis (cache)
SOURCES     arXiv, Semantic Scholar, web search (free tier), user files
CROSS-CUT   Docker Compose, CI, Langfuse tracing, eval harness
```

### 3.2 Model split (hybrid)

| Work                                             | Where                              | Why                                                              |
| ------------------------------------------------ | ---------------------------------- | ---------------------------------------------------------------- |
| Plan sub-questions, write the final cited report | Chat client's model (subscription) | Needs strong reasoning and long-form writing                     |
| Route, grade relevance, rewrite queries          | Local 3B model                     | Narrow yes/no or short-output tasks, run many times per question |
| Embedding, reranking                             | Local, CPU                         | Small models, no VRAM contention                                 |

### 3.3 Retrieve-and-verify graph

```
Route -> Retrieve (BM25 + vectors -> top 20 -> rerank -> top 5) -> Grade
  evidence thin?  -> Rewrite -> Retrieve   (max 2-3 loops)
  still thin?     -> External search -> ingest -> Retrieve
  enough          -> Evidence Pack (JSON: chunks + source id + page + URL + versions)
```

### 3.4 Ingestion graph

```
Fetch -> Parse -> Chunk (by section) -> Dedup -> Embed -> Upsert
```

Async, idempotent, status polled by job id. Human-approval interrupt for large sources.

### 3.5 MCP tools

| Tool                             | Purpose                                                    |
| -------------------------------- | ---------------------------------------------------------- |
| `search_evidence(query, k)`    | Run the retrieve-and-verify graph, return an evidence pack |
| `ingest_source(url_or_path)`   | Start ingestion, return job id                             |
| `ingest_status(job_id)`        | Poll a job                                                 |
| `list_sources()`               | What is in the corpus                                      |
| `get_source(id, page)`         | Full passage behind a citation                             |
| `save_note` / `recall_notes` | Long-term memory across sessions                           |

---

## 4. Quality, observability and traceability

### 4.1 Layered evals

| Layer      | Measures                                                  | Metrics                         |
| ---------- | --------------------------------------------------------- | ------------------------------- |
| Retrieval  | Did the right chunk come back?                            | recall@k, MRR, nDCG             |
| Component  | Router and grader accuracy vs labeled examples            | precision / recall              |
| Grounding  | Every claim supported; quoted spans exist in cited chunks | citation validity, faithfulness |
| End to end | Full question to correct cited answer                     | pass rate on gold set           |
| Decision support | "Problem to options, trade-offs and pitfalls" questions (Phase 13) | pitfall-checklist recall, rubric score; small, reported separately, never mixed with retrieval metrics |

- **Gold set:** 30-50 hand-verified questions with expected source passages. LLM-proposed questions (via the chat subscription) are allowed, but each is verified against the PDF by hand. **Actual state:** gold-v1 has 33 questions and gold-v2 has 90; both are agent-drafted and agent-audited, not human-verified (RESULTS.md sections 1 and 2b). The human review pack (`evals/gold/REVIEW_30.md`) is unfilled.
- **Run log:** every eval run stores config, git sha, corpus manifest hash, metrics. A comparison table of runs is the portfolio centerpiece.
- **Regression gate:** CI fails if retrieval metrics drop beyond a set tolerance.

### 4.2 Provenance and traceability

- Chunk fields: `doc_id`, `content_hash`, `page`, `section`, `parser_version`, `chunker_version`, `embedding_model`.
- **Frozen vs live corpus:** the ~100-paper eval corpus is frozen and versioned; later additions go to a live corpus so eval metrics never drift. See `Doc/decisions/001-frozen-vs-live-corpus.md`.
- **Paper fields:** `arxiv_id`, `arxiv_version`, `published`, `pdf_sha256`. A new arXiv version is a new manifest entry, never a silent overwrite. Evidence packs pass `published` to the client so recency is visible.
- Evidence packs pass all provenance fields through to the client.
- **Citation verifier:** checks quoted text exists in the cited chunk.
- Vector collection names include embedding model and chunker version. Changing either forces a clean re-index.

### 4.3 Observability

- JSON structured logs with a request id spanning MCP -> API -> graph nodes -> model calls.
- Langfuse (self-hosted, free) tracing per graph node: inputs, outputs, latency, token counts.
- Metrics worth watching: latency percentiles, loop counts, grader rejection rate, cache hit rate.

### 4.4 Reproducibility

Pinned dependencies and lockfile, temperature 0 for graders, **corpus manifest** (ids, hashes, fetch dates), **run manifest** saved with each eval.

### 4.5 Reliability

Idempotent ingestion, retries with backoff, timeouts, failed-document records instead of silent skips, checkpointed graph state, loop caps.

### 4.6 Security and hygiene

- Prompt-injection defenses: retrieved text marked untrusted in prompts, never triggers tool calls, adversarial test chunks in the suite.
- Secrets via env only, validated tool arguments, read-only by default.
- Ruff, a type checker (pyright or mypy), pytest, pre-commit, CI.
- Short decision records (ADRs) for key choices.

---

## 5. Repository layout

This is the layout as built on 2026-12-28. The original plan had an `evals/runner.py`; the runner now lives in `src/research_agent/evals/runner.py`.

```
ResearchAgent-LG/
├── pyproject.toml, uv.lock, .python-version
├── .env.example, .gitignore, .dockerignore, .pre-commit-config.yaml
├── Dockerfile, docker-compose.yml   # written; image not built; Qdrant server mode untested
├── README.md                        # overview, headline results, status table
├── Doc/
│   ├── PLAN.md                      # this file
│   ├── ARCHITECTURE.md, RESULTS.md, RESEARCH.md, MCP.md, LIVE.md
│   ├── decisions/                   # ADRs 001 to 007
│   └── learn/                       # eleven-chapter guided tour (index.html)
│
├── src/research_agent/
│   ├── config.py, schemas.py
│   ├── ingestion/, retrieval/, models/, graph/
│   ├── provenance/                  # hashing, manifest, citation verifier, quote matcher
│   ├── service/                     # the search facade used by both edges
│   ├── api/                         # FastAPI app
│   ├── mcp_server/                  # MCP tools, HTTP and OAuth transports
│   ├── research/                    # research harness: ledger, gate, web snapshots, brief, claim-support hint
│   ├── memory/, jobs/, live/        # notes, job queue, live corpus
│   ├── evals/                       # gold schema, metrics, runner, scorers, quote and chunk checks
│   └── observability/               # structured logging
│
├── scripts/                         # runnable entry points (fetch, build, index, run_eval, gate, serve, score, check)
├── evals/
│   ├── gold/                        # gold-v1, gold-v2, audit notes, spot-check list, REVIEW_30.md
│   ├── published/                   # run folders behind the published numbers (53)
│   ├── runs/                        # raw run folders
│   ├── baselines/, research/        # baseline comparison and research-harness experiments
│   ├── grader/, decision/, citations/
├── tests/                           # pytest suite, offline
├── .github/workflows/ci.yml
└── data/                            # PDFs, chunks, indexes, databases (git-ignored)
```

Rule: `src/` is importable logic, `scripts/` is things you run, `evals/` holds the gold sets and the run records, `data/` is never committed.

---

## 6. Technology choices

| Area          | Choice                                                | Reason                                            |
| ------------- | ----------------------------------------------------- | ------------------------------------------------- |
| Language      | Python 3.11+                                          | Ecosystem                                         |
| Orchestration | LangGraph                                             | Stateful graphs, checkpointing, human-in-the-loop |
| Vector DB     | Qdrant (pgvector as alternative)                      | Free, Docker, hybrid support                      |
| Local LLM     | Ollama, 3B Q4 (e.g. Qwen2.5 3B, Llama 3.2 3B)         | Fits 4 GB VRAM                                    |
| Embeddings    | bge-small (or similar) on CPU                         | Small, solid                                      |
| Reranker      | Small cross-encoder on CPU                            | Cheap precision gain                              |
| PDF parsing   | Start simple (PyMuPDF), evaluate Docling/Unstructured | Parsing quality drives retrieval quality          |
| API           | FastAPI + Pydantic                                    | Standard                                          |
| MCP           | Python MCP SDK / FastMCP                              | Standard                                          |
| Tracing       | Langfuse self-hosted                                  | Free, LangGraph-friendly                          |
| Eval metrics  | Own retrieval metrics + Ragas/DeepEval for grounding  | Control plus convenience                          |
| Infra         | Docker Compose, GitHub Actions                        | Standard                                          |
| Packaging/env | uv                                                    | Fast, lockfile (uv.lock) for reproducibility      |

Model names are starting points and are decided by eval results, not preference.

---

## 7. Phased roadmap

Every phase ends with a **checkpoint** and, from Phase 4 on, an **eval delta** (what the metrics did).

### Phase 0: Foundations

- uv environment: `uv sync` installs dependencies from the lockfile. `uv.lock` is committed. `pyproject.toml`, `.gitignore`, `.env.example`, `config.py`, editable install.
- Add: structured logging setup, ruff, pytest, pre-commit, run-manifest helper.
- **Checkpoint:** `from research_agent.config import settings` works; `uv run pytest` and `uv run ruff check .` run clean.

### Phase 1: Corpus

- `schemas.py` (`Paper`), arXiv client, `scripts/fetch_papers.py`.
- Add: **corpus manifest** (arxiv_id, arxiv_version, published, PDF sha256, fetch date, query used) and a snapshot version string marking the frozen eval corpus.
- Fetch ~100 papers across RAG, agents, evaluation, reranking, memory, orchestration.
- Choose papers as a stable test bed: a hand-approved seed list of landmark papers plus search to fill the rest (see ADR 001). Freshness is handled in Phase 12.
- **Checkpoint:** metadata JSON + PDFs on disk; manifest written; re-running changes nothing.

### Phase 2: Gold eval set and runner (before any retrieval)

- Read enough of the corpus to write 30-50 questions with expected papers/passages.
- Store in `evals/gold/`; define the schema; write `evals/runner.py` with retrieval metrics (recall@k, MRR, nDCG) and a run-log format.
- **Checkpoint:** runner executes against a dummy retriever and writes a run folder.

### Phase 3: Parse and chunk

- Parse PDFs, split by section, attach full provenance fields and versions.
- Unit tests for the chunker; inspect bad parses (tables, equations, two-column).
- **Checkpoint:** chunks file per paper; chunker tests pass; ADR 002 records chunking choices.

### Phase 4: Embed, store, baseline

- `docker-compose.yml` with Qdrant; embedding wrapper; versioned collections.
- Baseline vector-only retrieval.
- **Checkpoint / eval delta:** first logged baseline numbers.

### Phase 5: Hybrid search and reranking

- Add BM25 and a cross-encoder reranker. Ablate each separately.
- **Eval delta:** table showing vector vs hybrid vs hybrid+rerank.

### Phase 6: LangGraph retrieve-and-verify loop

- State, nodes (route, retrieve, grade, rewrite, external search, evidence pack), loop caps, checkpointing.
- Langfuse tracing on from the first run.
- Component evals for router and grader against labeled examples.
- **Eval delta:** end-to-end retrieval with and without the verify loop; grader accuracy.
- Optional: pull the on-demand external search (search -> ingest -> retrieve) forward if freshness matters; ingested papers go to the live corpus, not the frozen one.

### Phase 7: Grounding and citation verification

- Evidence pack schema with provenance; citation verifier; grounding evals.
- Prompt-injection test chunks in `tests/`.
- **Eval delta:** citation validity rate; injection tests pass.

### Phase 8: API

- FastAPI wrapper, request-id middleware, timeouts, retries, error shapes.
- **Checkpoint:** API contract tests pass.

### Phase 9: MCP server

- FastMCP tools, tuned tool descriptions, job-id pattern for slow work.
- Test each tool with MCP Inspector, then end to end with Claude Code, then Claude Desktop.
- **Checkpoint:** a real research question answered from Claude with verifiable citations.

### Phase 10: Async ingestion and memory

- Ingestion graph with worker, job status, idempotency, failed-document records, human-approval interrupt.
- Notes memory (`save_note` / `recall_notes`) in Postgres.

### Phase 11: Hardening and delivery

- GitHub Actions: lint, type check, tests, eval regression gate.
- Docker Compose for the whole stack; README with results table; ADRs finalized.
- Optional: tunnel or deployment for Claude.ai / ChatGPT with OAuth.

### Phase 12: Live corpus and wider sources

- Scheduled ingestion of new arXiv papers in chosen categories, Hugging Face daily papers, and lab blogs.
- Add non-paper source types: official docs and release notes, GitHub issues and discussions, engineering blogs and postmortems. Each chunk records `source_type` and date.
- Everything lands in the **live corpus**, never the frozen eval corpus (ADR 001).
- Digest tool: "what is new this week on topic X".
- **Sequencing:** this phase may be pulled forward to right after Phase 7 (before API, MCP and hardening) once the measurable core works, because freshness drives day-to-day usefulness.

### Phase 13: Decision-support evals

- A small rubric-based set of problem-style questions ("I need X under constraint Y; what are the options and what goes wrong?").
- Each question has a hand-written **checklist of known pitfalls**; the score is how many the answer surfaces, with citations.
- Reported as its own layer; compared against the LLM-alone and LLM + web search baselines.
- **Status:** pilot only. 10 agent-drafted questions, a scorer, and no scores reported. The baselines that exist so far are retrieval-citation baselines at n=12 (RESULTS.md 2i), not decision-support scores.

### Phase 14: Research harness (added after Phase 13, ADR 007)

- Built: a per-session ledger (SQLite), a verification gate that checks each quote against the stored PDF page or web snapshot, bounded tool outputs, a `research_protocol` prompt, and 11 MCP tools. Details: Doc/RESEARCH.md.
- Measured: two experiments (RESULTS.md 2f, single questions: a tie; 2g, multi-turn threads: the memory claim is not supported). An earlier claim that the gate gave 0 unverified against 5 was a matcher bug plus double counting and is corrected in 2g.
- Status: the harness is kept as a verified-citation layer. It is not shown to save tokens or improve worker output. Human review of its question sets has not been done.

---

## 8. Risks and mitigations

| Risk                                            | Mitigation                                                                                   |
| ----------------------------------------------- | -------------------------------------------------------------------------------------------- |
| PDF parsing quality is poor on tables/equations | Inspect parses early (Phase 3), compare parsers via evals, accept and document limits        |
| 3B grader makes mistakes                        | Strict structured output, measured error rate, conservative thresholds, loop caps            |
| 4 GB VRAM contention                            | Embeddings and reranker on CPU; one local LLM loaded at a time; watch GPU usage during evals |
| Gold set is too small or biased                 | Hand-verify everything; expand over time; track set version in run manifests                 |
| Prompt injection via papers or web              | Untrusted-content framing, no tool calls from retrieved text, adversarial tests              |
| arXiv rate limits                               | 3 s delay, caching, idempotent fetch                                                         |
| Free-tier API limits or terms change            | Keep providers behind one interface; project works without them                              |
| Client tool timeouts                            | Job-id pattern for anything slow                                                             |
| Remote clients can't reach localhost            | Defer; use local clients first, tunnel or deploy at the end                                  |
| Scope creep ("research anything")               | Finish the measurable core (Phases 2-7) before widening sources; each widening needs an eval |
| Wider sources add noise                         | Source-type and date tags, distractors kept in evals, never write gold questions from noise  |
| We do not beat a plain LLM or web search        | Baseline rows in the results table; report honestly; narrow the claim to what is measured    |

---

## 9. Definition of done

- A question asked in Claude returns a report whose citations each resolve to a real chunk, verified by the citation verifier.
- README shows a results table: baseline vs hybrid vs rerank vs verify loop, with recall@k / MRR / citation validity.
- CI passes and blocks retrieval regressions.
- Every answer is traceable: request id -> trace -> chunk -> PDF page.
- Whole stack starts with `docker compose up` plus one documented command.
- Decision records explain the main design choices.

---

## 10. Working agreement

- Build in the order above. Do not start retrieval before the eval runner exists.
- At each checkpoint, stop, run it, and make sure you can explain why each file exists.
- Record non-obvious choices as short ADRs in `Doc/decisions/`.
- Update this file when the plan changes, and bump the "Last updated" date.
- Every source file carries teaching comments: a module docstring (what it does, why it exists, how it fits) and inline comments that explain *why* and name the concept. This applies to all future phases.
- Use uv for all dependency and environment management. Never `pip install`.

### Tooling commands

| Task                       | Command                          |
| -------------------------- | -------------------------------- |
| Install deps from lockfile | `uv sync`                        |
| Add a runtime dependency   | `uv add <pkg>`                   |
| Add a dev dependency       | `uv add --dev <pkg>`             |
| Run tests                  | `uv run pytest`                  |
| Lint                       | `uv run ruff check .`            |
| Format                     | `uv run ruff format .`           |
| Type check                 | `uv run pyright`                 |
| Run a script               | `uv run python scripts/<name>.py` |
