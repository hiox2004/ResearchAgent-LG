"""Command-line entry point: build or resume the frozen eval corpus.

Usage:  uv run python scripts/fetch_papers.py [--target 100]

Concept: a thin edge. This script only reads arguments, sets up logging and
clients, and calls build_corpus(). All the logic lives in the package, where it
is tested. Re-running is safe: papers already stored and intact are skipped.
"""

import argparse

from research_agent.config import settings
from research_agent.ingestion.arxiv_client import ArxivClient
from research_agent.ingestion.build_corpus import build_corpus
from research_agent.ingestion.downloader import make_client
from research_agent.ingestion.seeds import TARGET_SIZE
from research_agent.observability.logs import bind_request_id, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=TARGET_SIZE, help="corpus size to reach")
    args = parser.parse_args()

    setup_logging()
    # One request id for the whole run, so every log line can be filtered together.
    bind_request_id()

    with make_client() as http:
        report = build_corpus(settings.data_dir, ArxivClient(), http, target_size=args.target)
    print(report.summary())


if __name__ == "__main__":
    main()
