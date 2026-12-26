"""Indexing: embed every stored chunk once and load the vectors into the vector store.

What: `index_chunks` reads every chunk that the build step wrote for the frozen corpus,
turns each chunk's text into a vector with the embedding model, and upserts the vector
and its payload into one Qdrant collection. Why: retrieval compares a question's vector
with the chunk vectors, so the vectors must exist before any search can run. How it fits:
ingestion/build_chunks.py writes the chunk files, and provenance/corpus_manifest.py names
which papers belong to the corpus. retrieval/vector.py owns the collection and the point
layout; this module decides only what to embed, in what batches, and when to skip.
scripts/index_chunks.py is the thin command-line wrapper around index_chunks().
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient

from research_agent.ingestion.build_chunks import load_chunks
from research_agent.models.base import Embedder
from research_agent.observability.logs import get_logger
from research_agent.provenance.corpus_manifest import CorpusManifest
from research_agent.retrieval.vector import VectorStore, collection_name
from research_agent.schemas import Chunk

log = get_logger(__name__)

# Concept: progress logging. A log line for every batch would flood the output on a big
# corpus. Logging every tenth batch still shows the run is moving, and it stays quiet.
_LOG_EVERY_BATCHES = 10


# Concept: a result object, the same idea as BuildReport. The caller and the tests read the
# counts and the skip flag directly, instead of parsing a printed line.
@dataclass
class IndexReport:
    n_chunks: int = 0  # chunks in the corpus, whether or not they were embedded this run
    n_indexed: int = 0  # chunks embedded and upserted by this run (0 when skipped)
    skipped: bool = False  # True when the collection already held every chunk
    collection: str = ""  # the Qdrant collection name; empty when the corpus has no chunks

    def summary(self) -> str:
        if self.n_chunks == 0:
            return "nothing to index: the corpus has no chunks"
        if self.skipped:
            return f"{self.collection}: already holds all {self.n_chunks} chunks, skipped"
        return f"{self.collection}: indexed {self.n_indexed} of {self.n_chunks} chunks"


def _load_all_chunks(data_dir: Path, manifest: CorpusManifest) -> list[Chunk]:
    """Load every chunk of every manifest entry, in sorted key order."""
    # Concept: sorted keys. The same order on every run means the same batches, the same
    # log lines and the same report, however the manifest dict was filled in.
    chunks: list[Chunk] = []
    for key in sorted(manifest.entries):
        chunks.extend(load_chunks(data_dir, key))
    return chunks


def _single_chunker_version(chunks: list[Chunk]) -> str:
    """Return the chunker version all chunks share, or raise if they disagree."""
    # Concept: one index, one chunking rule. Vectors from chunks cut by two different
    # chunker versions would sit side by side in one collection with no way to tell which
    # rule made which point. Refusing the mix keeps each collection traceable to one rule.
    first = chunks[0].chunker_version
    versions = {chunk.chunker_version for chunk in chunks}
    if len(versions) > 1:
        raise ValueError(
            f"chunks come from more than one chunker_version: {sorted(versions)}. "
            "Rebuild the chunks with scripts/build_chunks.py so they share one version."
        )
    return first


def index_chunks(
    data_dir: Path,
    manifest: CorpusManifest,
    embedder: Embedder,
    client: QdrantClient,
    batch_size: int = 128,
    # Concept: an injected naming rule. The frozen corpus uses collection_name ("chunks__...").
    # The live corpus passes live_collection_name ("live__...") so its vectors land in a
    # separate collection. The default keeps every existing caller unchanged.
    name_fn: Callable[[str, str], str] = collection_name,
) -> IndexReport:
    """Embed and upsert every chunk of the corpus into its vector collection."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")

    chunks = _load_all_chunks(data_dir, manifest)
    # Concept: an empty corpus is a normal answer, not a crash. There is nothing to embed,
    # so we report zero and stop before we try to name a collection.
    if not chunks:
        log.info("index_nothing_to_do")
        return IndexReport()

    # Concept: the collection name encodes the embedding model and the chunker version.
    # Two different models or two different chunking rules therefore never share a
    # collection, and the name alone tells a reader which vectors they are looking at.
    name = name_fn(embedder.name, _single_chunker_version(chunks))
    store = VectorStore(client, name, embedder.dim)
    report = IndexReport(n_chunks=len(chunks), collection=name)

    # ---- Skip path: the collection already holds every chunk ----
    # Concept: idempotency by count. Embedding is the slow step, so we avoid it when we can.
    # Point ids come from the content hashes, so the same chunks always map to the same
    # points. And the collection name already fixes the model and the chunker. Together,
    # a matching count means the stored vectors are the ones we would compute again.
    if store.count() == len(chunks):
        report.skipped = True
        log.info("index_skipped", collection=name, n_chunks=len(chunks))
        return report

    # ---- Work path: embed and upsert in batches ----
    # Concept: batching. Models run faster on a batch than on one text at a time, and a
    # batch bounds memory. Upsert is also idempotent, so a rerun after a crash simply
    # writes the same points again.
    for batch_number, start in enumerate(range(0, len(chunks), batch_size), start=1):
        batch = chunks[start : start + batch_size]
        vectors = embedder.embed_passages([chunk.text for chunk in batch])
        store.upsert(batch, vectors)
        report.n_indexed += len(batch)
        if batch_number % _LOG_EVERY_BATCHES == 0:
            log.info("index_progress", collection=name, indexed=report.n_indexed)

    log.info("index_done", collection=name, n_indexed=report.n_indexed)
    return report
