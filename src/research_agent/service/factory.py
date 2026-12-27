"""Build the production ResearchService from the files on disk.

What: two builders. `build_service()` loads the frozen corpus manifest and chunk files and builds
the hybrid (BM25 + vector, fused by RRF) + cross-encoder rerank retriever that the evals measured.
`build_live_service()` does the same for the LIVE corpus (recently added papers under data/live/).
Both wrap their retriever in a ResearchService.

Why: the API and the MCP server must serve exactly the system the eval table describes, not a
lookalike. One factory, used by both edges, is the guarantee. The live builder reuses the same
construction, only the inputs differ (its manifest, its chunk folder, its Qdrant collection), so
the live search is the same pipeline, not a second implementation. It deliberately has no LLM: the
verify loop is an eval-measured option, but it costs ~20 grader calls per question and needs
Ollama, so the default service stays CPU-only and fast.

How it fits: mirrors scripts/run_eval.py `build_retriever("hybrid-rerank")`. Requires the corpus
(`scripts/fetch_papers.py`), chunks (`build_chunks.py`) and the vector index (`index_chunks.py`)
to have been built; for live search, `scripts/update_live.py` then `scripts/index_live.py`. Heavy
imports happen inside the functions so importing this module is cheap.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from research_agent.config import settings
from research_agent.provenance.corpus_manifest import CorpusManifest
from research_agent.service.core import ResearchService

FETCH_K = 20  # candidates fetched per retriever before fusion/rerank, as in the evals

LIVE_EMPTY_MESSAGE = "No live papers indexed: run scripts/update_live.py then scripts/index_live.py"


class LiveCorpusEmpty(RuntimeError):
    """Raised when the live corpus has no indexed chunks yet.

    Concept: a specific exception type lets the edges (API, MCP) turn this one situation into a
    clear, named answer (HTTP 503 with a code, or a tool error) instead of a generic failure.
    It is not cached: the next request tries the build again, so indexing new papers takes
    effect without a restart of the empty state (once a live service has been built, it is kept).
    """


# Concept: a collection-name function. The frozen and live corpora use different Qdrant
# collections (ADR 001), so the shared builder takes the naming rule as an argument.
CollectionFor = Callable[[str, str], str]


def _assemble(
    data_dir: Path, manifest: CorpusManifest, collection_for: CollectionFor
) -> ResearchService:
    """Shared construction: vector store + BM25 + hybrid fusion + rerank, wrapped as a service.

    Concept: one place builds the retriever stack, so the frozen and live services are the same
    pipeline. Only three inputs differ: the chunk folder (`data_dir`), the manifest, and which
    Qdrant collection to search (`collection_for`).
    """
    from research_agent.ingestion.chunking import CHUNKER_VERSION
    from research_agent.models.embeddings import FastEmbedder
    from research_agent.provenance.citation_verifier import load_chunks_by_id
    from research_agent.research.verify import make_quote_checker
    from research_agent.retrieval.bm25 import Bm25Retriever, load_corpus_chunks
    from research_agent.retrieval.fusion import HybridRetriever
    from research_agent.retrieval.rerank import CrossEncoderReranker, RerankRetriever
    from research_agent.retrieval.vector import VectorRetriever, VectorStore, make_client

    embedder = FastEmbedder()
    # Concept: the collection name includes the embedder name and chunker version, so vectors
    # from a different model or chunker can never be mixed into this search.
    store = VectorStore(make_client(), collection_for(embedder.name, CHUNKER_VERSION), embedder.dim)
    vector = VectorRetriever(embedder, store, name="vector")
    bm25 = Bm25Retriever(load_corpus_chunks(data_dir, manifest), name="bm25")
    hybrid = HybridRetriever([bm25, vector], fetch_k=FETCH_K, name="hybrid")
    retriever = RerankRetriever(
        hybrid, CrossEncoderReranker(), fetch_k=FETCH_K, name="hybrid-rerank"
    )
    # Concept: quotes are chosen among candidates that really appear on the PDF page, so what
    # search returns also passes the research gate (a review found the two could disagree).
    return ResearchService(
        retriever,
        load_chunks_by_id(data_dir, manifest),
        manifest,
        quote_ok=make_quote_checker(settings.data_dir),
    )


def build_service() -> ResearchService:
    """The frozen evaluation corpus. Behaviour is the same as before the live corpus existed."""
    from research_agent.ingestion.seeds import SNAPSHOT_VERSION
    from research_agent.provenance.corpus_manifest import load_manifest
    from research_agent.retrieval.vector import collection_name

    manifest = load_manifest(settings.data_dir / "corpus_manifest.json", SNAPSHOT_VERSION)
    return _assemble(settings.data_dir, manifest, collection_name)


def build_live_service() -> ResearchService:
    """The live corpus: recently added papers, kept apart from the frozen eval index (ADR 001)."""
    from research_agent.live.feed import LIVE_SNAPSHOT_VERSION, live_dir, live_manifest_path
    from research_agent.provenance.corpus_manifest import load_manifest
    from research_agent.retrieval.vector import live_collection_name

    # Concept: the live manifest has its own snapshot name, so load_manifest refuses to read the
    # frozen manifest here by mistake.
    manifest = load_manifest(live_manifest_path(settings.data_dir), LIVE_SNAPSHOT_VERSION)
    root = live_dir(settings.data_dir)
    # Concept: check before the heavy work. With no chunk file on disk there is nothing to search,
    # and we say so plainly instead of loading an empty index. An empty or missing manifest has no
    # entries, so `any` is False for it too.
    if not any((root / "chunks" / f"{key}.jsonl").exists() for key in manifest.entries):
        raise LiveCorpusEmpty(LIVE_EMPTY_MESSAGE)
    # Concept: the chunks come from the live folder (data/live/chunks), not the frozen one, and the
    # vectors from the live collection. Both are passed to the same builder as the frozen service.
    return _assemble(root, manifest, live_collection_name)
