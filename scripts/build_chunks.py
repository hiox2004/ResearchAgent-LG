"""Command-line entry point: parse and chunk every PDF in the frozen corpus.

Usage:  uv run python scripts/build_chunks.py

Concept: a thin edge. This script only sets up logging, loads the corpus manifest and
calls build_all_chunks(). All the logic lives in the package, where it is tested.
Re-running is safe: papers whose chunks are already up to date are skipped.
"""

from research_agent.config import settings
from research_agent.ingestion.build_chunks import build_all_chunks
from research_agent.ingestion.seeds import SNAPSHOT_VERSION
from research_agent.observability.logs import bind_request_id, setup_logging
from research_agent.provenance.corpus_manifest import load_manifest


def main() -> None:
    setup_logging()
    # One request id for the whole run, so every log line can be filtered together.
    bind_request_id()

    # Concept: the manifest is the source of truth for which PDFs belong to the corpus.
    # load_manifest() refuses a file from a different snapshot, so we cannot chunk the
    # wrong corpus by accident.
    manifest = load_manifest(settings.data_dir / "corpus_manifest.json", SNAPSHOT_VERSION)
    report = build_all_chunks(settings.data_dir, manifest)
    print(report.summary())


if __name__ == "__main__":
    main()
