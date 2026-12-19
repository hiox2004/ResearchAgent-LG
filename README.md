# ResearchAgent-LG

A research assistant over ML/AI papers, served over MCP (Model Context Protocol) so a chat client such as Claude Desktop or Claude Code can ask it questions. It is built on RAG (retrieval-augmented generation) and LangGraph, and it is designed to be measurable, traceable and reproducible from the first commit. The goal is a report where every claim points to a real passage in a real paper. It runs at zero cost, with local models only.

> **Status: early build.** Phases 0, 1 and 2 are done. Retrieval, the MCP server and the results table do not exist yet. Full plan: [Doc/PLAN.md](Doc/PLAN.md).

## Status

| Phase | Name | State |
| ----- | ---- | ----- |
| 0 | Foundations (uv, config, logging, lint, tests) | Done |
| 1 | Corpus (frozen eval corpus, manifest) | Done |
| 2 | Gold eval set and runner | Done |
| 3 | Parse and chunk | Next |
| 4 | Embed, store, vector baseline | Planned |
| 5 | Hybrid search and reranking | Planned |
| 6 | LangGraph retrieve-and-verify loop | Planned |
| 7 | Grounding and citation verification | Planned |
| 8 | FastAPI layer | Planned |
| 9 | MCP server | Planned |
| 10 | Async ingestion and notes memory | Planned |
| 11 | Hardening and delivery (CI, Docker) | Planned |
| 12 | Latest-updates feed | Planned |

## Results

Every metric is measured against the frozen eval corpus. Rows fill in as the phases land.

| Run | Retriever | recall@5 | MRR | nDCG | citation validity |
| --- | --------- | -------- | --- | ---- | ----------------- |
| Baseline | Vector only | n/a (not yet measured) | n/a (not yet measured) | n/a (not yet measured) | n/a (not yet measured) |
| Hybrid | BM25 + vector | n/a (not yet measured) | n/a (not yet measured) | n/a (not yet measured) | n/a (not yet measured) |
| Hybrid + rerank | BM25 + vector + cross-encoder | n/a (not yet measured) | n/a (not yet measured) | n/a (not yet measured) | n/a (not yet measured) |
| Verify loop | Full LangGraph graph | n/a (not yet measured) | n/a (not yet measured) | n/a (not yet measured) | n/a (not yet measured) |

These numbers will fill in as phases land (first baseline in Phase 4, the full table by Phase 11).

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
