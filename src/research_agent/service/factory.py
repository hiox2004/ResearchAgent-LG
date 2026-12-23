"""Build the production ResearchService from the files on disk.

What: loads the frozen corpus manifest and chunk files, builds the same hybrid (BM25 + vector,
fused by RRF) + cross-encoder rerank retriever that the evals measured, and wraps it in a
ResearchService.

Why: the API and the MCP server must serve exactly the system the eval table describes, not a
lookalike. One factory, used by both edges, is the guarantee. It deliberately has no LLM: the
verify loop is an eval-measured option, but it costs ~20 grader calls per question and needs
Ollama, so the default service stays CPU-only and fast.

How it fits: mirrors scripts/run_eval.py `build_retriever("hybrid-rerank")`. Requires the corpus
(`scripts/fetch_papers.py`), chunks (`build_chunks.py`) and the vector index (`index_chunks.py`)
to have been built; heavy imports happen inside the function so importing this module is cheap.
"""

from __future__ import annotations

from research_agent.config import settings
from research_agent.service.core import ResearchService

FETCH_K = 20  # candidates fetched per retriever before fusion/rerank, as in the evals


def build_service() -> ResearchService:
    from research_agent.ingestion.chunking import CHUNKER_VERSION
    from research_agent.ingestion.seeds import SNAPSHOT_VERSION
    from research_agent.models.embeddings import FastEmbedder
    from research_agent.provenance.citation_verifier import load_chunks_by_id
    from research_agent.provenance.corpus_manifest import load_manifest
    from research_agent.retrieval.bm25 import Bm25Retriever, load_corpus_chunks
    from research_agent.retrieval.fusion import HybridRetriever
    from research_agent.retrieval.rerank import CrossEncoderReranker, RerankRetriever
    from research_agent.retrieval.vector import (
        VectorRetriever,
        VectorStore,
        collection_name,
        make_client,
    )

    manifest = load_manifest(settings.data_dir / "corpus_manifest.json", SNAPSHOT_VERSION)
    embedder = FastEmbedder()
    store = VectorStore(
        make_client(), collection_name(embedder.name, CHUNKER_VERSION), embedder.dim
    )
    vector = VectorRetriever(embedder, store, name="vector")
    bm25 = Bm25Retriever(load_corpus_chunks(settings.data_dir, manifest), name="bm25")
    hybrid = HybridRetriever([bm25, vector], fetch_k=FETCH_K, name="hybrid")
    retriever = RerankRetriever(
        hybrid, CrossEncoderReranker(), fetch_k=FETCH_K, name="hybrid-rerank"
    )
    return ResearchService(retriever, load_chunks_by_id(settings.data_dir, manifest), manifest)
