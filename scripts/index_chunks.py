"""Command-line entry point: embed every chunk and store the vectors in Qdrant.

Usage:  uv run python scripts/index_chunks.py

Concept: a thin edge. This script only sets up logging, loads the corpus manifest, creates
the embedding model and the vector client, and calls index_chunks(). All the logic lives in
the package, where it is tested. Re-running is safe: when the collection already holds every
chunk, the run reports skipped and embeds nothing.
"""

from research_agent.config import settings
from research_agent.ingestion.seeds import SNAPSHOT_VERSION
from research_agent.models.embeddings import FastEmbedder
from research_agent.observability.logs import bind_request_id, setup_logging
from research_agent.provenance.corpus_manifest import load_manifest
from research_agent.retrieval.indexing import index_chunks
from research_agent.retrieval.vector import make_client


def main() -> None:
    setup_logging()
    # One request id for the whole run, so every log line can be filtered together.
    bind_request_id()

    # Concept: the manifest still decides which papers belong to the corpus. Indexing reads
    # the chunks of exactly those papers, so the index can never drift from the snapshot.
    manifest = load_manifest(settings.data_dir / "corpus_manifest.json", SNAPSHOT_VERSION)
    # Concept: make_client() picks the mode. With QDRANT_URL set it talks to the docker
    # server; without it, Qdrant runs embedded under data/qdrant with no server needed.
    embedder = FastEmbedder()
    client = make_client()

    report = index_chunks(settings.data_dir, manifest, embedder, client)
    print(report.summary())
    print(f"collection: {report.collection}")


if __name__ == "__main__":
    main()
