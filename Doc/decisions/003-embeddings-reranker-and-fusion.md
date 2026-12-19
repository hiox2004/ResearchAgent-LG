# ADR 003: Embeddings, reranker, fusion and vector store

## Status

Accepted, 2026-12-19.

## Context

The plan needs retrieval that fits a 4 GB GPU and a laptop CPU, runs at zero cost, and can
be compared fairly. The embedding model and reranker must not compete with the local LLM
(Phase 6) for VRAM.

## Decision

- **Embeddings and reranker via `fastembed` (ONNX, CPU).** No PyTorch install, no VRAM use.
  Embedding model `BAAI/bge-small-en-v1.5` (384 dimensions, 67 MB). Reranker
  `Xenova/ms-marco-MiniLM-L-6-v2` (80 MB). Embedding all 4,663 chunks takes about 2.5
  minutes on CPU.
- **Vector store: Qdrant, embedded mode by default** (`QdrantClient(path=...)`), with a
  `docker-compose.yml` for server mode. Same client API either way, chosen by
  `QDRANT_URL`. The collection name embeds the model and chunker version.
- **BM25 via `bm25s`**, built in memory at start (under a second), no persistence.
- **Fusion by reciprocal rank** with constant 60, fetching 20 candidates per retriever and
  returning 5. Rank fusion because BM25 scores and cosine similarities are on different
  scales.
- **Reranking** applies the cross-encoder to the top 20 candidates and keeps 5.

## Measured findings (33 gold questions, passage level, k=5)

| Retriever | recall@5 | MRR | nDCG |
| --------- | -------- | --- | ---- |
| Vector | 0.621 | 0.431 | 0.471 |
| BM25 | 0.773 | 0.519 | 0.579 |
| Hybrid | 0.773 | 0.596 | 0.638 |
| Vector + rerank | 0.833 | 0.657 | 0.698 |
| Hybrid + rerank | 0.894 | 0.663 | 0.717 |

- Hybrid beats vector alone significantly. Hybrid does NOT significantly beat BM25 alone,
  so on this corpus BM25 carries most of the lexical signal and fusion's extra value is
  unproven. Scientific text full of method names and numbers favors exact-word matching.
- Reranking is the largest single gain. Hybrid + rerank beats the vector baseline by
  +0.27 recall (95% interval +0.12 to +0.42).
- **The BGE query instruction did not help measurably** (+0.06 passage recall, inside the
  noise). fastembed 0.10.0 does not add the instruction itself: `query_embed` and
  `passage_embed` return identical vectors for the same text. We made it an explicit
  option, default off.

## Caveats

- 33 questions is a small set. Intervals are wide, and agent-drafted gold is not
  human-reviewed. Differences between adjacent rows are mostly not significant on their own.
- Many gold questions name their paper, which makes paper-level scores (about 0.95) easy.
  Passage level is the honest headline.
- **Docker server mode is untested**: the Docker daemon was not running during development.
  Only embedded mode has been exercised end to end.

## Alternatives considered

- **sentence-transformers + PyTorch:** the plan's first idea; heavier install, no benefit at
  this model size.
- **pgvector:** fine, but would add Postgres before it is otherwise needed (Phase 10).
- **A larger reranker (bge-reranker-base, 1 GB):** possible later ablation if rerank latency
  and quality trade-offs matter.
