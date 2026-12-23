# ResearchAgent-LG

A research assistant over ML/AI papers, served over MCP (Model Context Protocol) so a chat client such as Claude Desktop or Claude Code can ask it questions. It is built on RAG (retrieval-augmented generation) and LangGraph, and it is designed to be measurable, traceable and reproducible from the first commit. The goal is a report where every claim points to a real passage in a real paper. It runs at zero cost, with local models only.

> **Status: measurable core done.** Phases 0 to 7 are done: corpus, chunking, hybrid retrieval with reranking, a verify loop, and verified citations, all measured (see [Doc/RESULTS.md](Doc/RESULTS.md)). The API, MCP server and live-updates feed do not exist yet. A guided, diagram-based tour lives in [Doc/learn/](Doc/learn/index.html). Full plan: [Doc/PLAN.md](Doc/PLAN.md).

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
| 8 | FastAPI layer | Done (`scripts/serve_api.py`; 20 contract tests) |
| 9 | MCP server | Done: stdio, token-protected HTTP, and OAuth 2.1 mode for web connectors (Doc/MCP.md, ADR 006). Tested locally with a 9-step smoke flow; not yet tried from Claude clients or claude.ai itself |
| 10 | Async ingestion and notes memory | Done, on SQLite not Postgres (ADR 004): idempotent job queue with retries and approval pause, FTS notes. Not yet wired to a live ingest worker |
| 11 | Hardening and delivery (CI, Docker) | Partly done: CI workflow, eval regression gate, Dockerfile (image never built; daemon was off) |
| 12 | Latest-updates feed | Built and tested offline with fakes (ADR 005); never run against live arXiv. HF papers, blogs and GitHub issues not built |
| 13 | Decision-support evals | Pilot only: 10 agent-drafted questions and a scorer, no scores reported (needs human-written checklists) |

## Results

Full ledger with limits and observations: [Doc/RESULTS.md](Doc/RESULTS.md). The numbers below are on gold-v1 (33 questions, easier). The current headline, on the harder gold-v2 held-out test split, is in section 2b of the ledger: hybrid + rerank 0.812 recall@5 (test, n=32) and 0.741 (dev, n=58); fusion and reranking are not proven better than BM25 alone; the verify loop gives a small ranking gain (MRR +0.042) and no recall gain.

Every metric is measured against the frozen eval corpus. Rows fill in as the phases land.

All rows: k=5, 33 gold questions, corpus `eval-snapshot-v1`. Values are means with 95% bootstrap intervals. "Passage" is the strict level: the right paper, the right page, and a chunk that contains the gold quote. "Paper" is lenient and inflated, because many questions name the paper.

| Run | Level | recall@5 | MRR | nDCG | citation validity |
| --- | ----- | -------- | --- | ---- | ----------------- |
| Random (floor) | passage | 0.000 | 0.000 | 0.000 | n/a |
| Vector (bge-small-en-v1.5) | passage | 0.621 [0.45, 0.79] | 0.431 | 0.471 | n/a |
| Vector + BGE query instruction | passage | 0.682 [0.53, 0.85] | 0.466 | 0.512 | n/a |
| BM25 | passage | 0.773 [0.62, 0.91] | 0.519 | 0.579 | n/a |
| Hybrid (BM25 + vector, RRF) | passage | 0.773 [0.62, 0.91] | 0.596 | 0.638 | n/a |
| Vector + rerank | passage | 0.833 [0.70, 0.94] | 0.657 | 0.698 | n/a |
| **Hybrid + rerank** | **passage** | **0.894 [0.79, 0.99]** | **0.663** | **0.717** | n/a |
| Hybrid + rerank + verify loop (Qwen2.5 3B grader) | passage | 0.894 [0.77, 0.99] | 0.693 | 0.742 | n/a |

Paired comparisons at passage level (per-question differences, 95% bootstrap interval, `scripts/compare_runs.py`):

| Change | recall@5 | Verdict |
| ------ | -------- | ------- |
| Vector to BM25 | +0.15 [0.00, +0.30] | not significant |
| Vector to hybrid | +0.15 [+0.06, +0.27] | significant (recall, MRR, nDCG) |
| BM25 to hybrid | +0.00 [-0.15, +0.15] | not significant: fusion adds nothing provable over BM25 here |
| Hybrid to hybrid + rerank | +0.12 [+0.03, +0.24] | significant for recall only |
| **Vector to hybrid + rerank** | **+0.27 [+0.12, +0.42]** | **significant (recall, MRR, nDCG)** |

Page-level and paper-level rows for every variant are in `evals/published/`. The query-instruction variant is **inconclusive**: its intervals overlap the baseline at every level, so no claim is made. The gold set is agent-drafted and not human-reviewed, so treat absolute numbers as indicative and compare rows against each other. Run folders with manifests are in `evals/published/`.

The remaining rows fill in as phases land.

## What exists today

- **Frozen eval corpus `eval-snapshot-v1`:** 100 arXiv papers. 27 are hand-picked landmark seeds (RAG, agents, evaluation, reranking, memory, orchestration, foundations). 73 come from topic searches that fill the remaining slots.
- **Corpus manifest:** [data/corpus_manifest.json](data/corpus_manifest.json) records each paper's arXiv id, version, publish date, query used and a SHA-256 hash of its PDF. A new arXiv version becomes a new entry, never a silent overwrite.
- **Gold set `gold-v1`:** 33 questions, each answered by a verbatim quote on a specific PDF page. Drafted by agents, every quote mechanically verified to exist on its page, cross-checked by an independent second agent, **not human-reviewed**. Treat absolute scores as indicative; compare runs against each other.
- **Eval runner:** recall@k, MRR and nDCG with bootstrap confidence intervals, tested with oracle (1.0), empty (0.0) and random (floor) retrievers. Each run writes a folder with a manifest recording git sha, corpus hash and gold version.
- **Structured logging** with key=value fields, so runs can be read by people and by tools.
- **Run manifests** helper, which will record config, git commit and corpus hash for every eval run.
- **ADR 001** ([Doc/decisions/001-frozen-vs-live-corpus.md](Doc/decisions/001-frozen-vs-live-corpus.md)) explains why the eval corpus is frozen and why newer papers go to a separate live corpus. Scores never mix the two.

## Quickstart

This project uses [uv](https://docs.astral.sh/uv/) only. Do not use `pip`.

```bash
uv sync                               # install dependencies from uv.lock
cp .env.example .env                  # copy the settings template (edit if needed)
uv run python scripts/fetch_papers.py  # download the corpus (about 5 minutes)
uv run python -m pytest               # run the tests
uv run ruff check .                   # lint
```

The fetch takes about 5 minutes because arXiv asks clients to wait 3 seconds between requests. Re-running the script is safe and changes nothing once the corpus exists.

PDFs are written to `data/`, which is git-ignored. Only `data/corpus_manifest.json` is committed, so anyone can check that their downloads match the hashes.

## Run it

After the corpus, chunks and index exist (`fetch_papers.py`, `build_chunks.py`, `index_chunks.py`):

```bash
uv run python scripts/serve_api.py     # HTTP: GET /health, GET /papers, POST /search
uv run python scripts/serve_mcp.py     # MCP over stdio, for Claude Code or Claude Desktop (Doc/MCP.md)
```

Both return verbatim quotes with page, PDF hash and a `verified` flag, never a generated answer, so there is nothing that can invent a citation. Both run the same CPU-only hybrid + rerank retriever the eval table measures. `scripts/regression_gate.py` fails if a new eval run scores below a published baseline.

## Repo layout

```
ResearchAgent-LG/
├── pyproject.toml             # dependencies and tool settings
├── Doc/
│   ├── PLAN.md                # the project plan and roadmap
│   └── decisions/             # ADRs (001-frozen-vs-live-corpus.md)
├── src/research_agent/
│   ├── config.py              # settings loaded from env and .env
│   ├── schemas.py             # shared data shapes (Paper, ...)
│   ├── ingestion/             # arXiv client, PDF download, seed list, corpus build
│   ├── observability/         # structured logging
│   └── provenance/            # hashing and manifest helpers
├── scripts/                   # runnable entry points (fetch_papers.py)
├── tests/                     # pytest suite
└── data/                      # PDFs and generated files (git-ignored)
```

## Design principles

- **Eval-driven.** The eval set and runner come before retrieval code. A change stays only if the metrics say it helps.
- **Provenance everywhere.** Each record carries its source id, content hash, version and page, so any claim can be traced to a PDF page.
- **Reproducible.** Pinned dependencies, a corpus manifest with hashes, and a run manifest for every evaluation.
- **Thin edges, fat core.** The MCP and API layers hold no logic. Everything lives in the core package.
- **Untrusted content.** Text from papers and the web is treated as data, never as instructions. Prompt-injection tests are part of the suite.
