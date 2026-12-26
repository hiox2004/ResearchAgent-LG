"""Command-line entry point: chunk and embed the live papers into their own Qdrant collection.

Usage:  uv run python scripts/index_live.py

Concept: a thin edge. This script only sets up logging, creates the embedding model and the
vector client, and calls index_live(). All the logic lives in the package, where it is tested.
It reads data/live only and writes data/live/chunks plus a "live__" collection, so the frozen
corpus and its eval index are never touched. Re-running is safe: up-to-date chunks are skipped
and a collection that already holds every chunk is not re-embedded.
"""

from research_agent.config import settings
from research_agent.live.index import index_live
from research_agent.models.embeddings import FastEmbedder
from research_agent.observability.logs import bind_request_id, setup_logging
from research_agent.retrieval.vector import make_client


def main() -> None:
    setup_logging()
    # One request id for the whole run, so every log line can be filtered together.
    bind_request_id()

    # Concept: the same edge objects as index_chunks.py. The embedder picks the model and
    # make_client() picks the mode (server when QDRANT_URL is set, embedded otherwise).
    embedder = FastEmbedder()
    client = make_client()

    report = index_live(settings.data_dir, embedder, client)
    print(report.summary())
    print(f"collection: {report.collection or '(none)'}")


if __name__ == "__main__":
    main()
