"""Command-line entry point: add recent arXiv papers to the live corpus.

Usage:  uv run python scripts/update_live.py [--categories cs.CL cs.IR cs.LG] [--days 7]
                                              [--max-results 25] [--dry-run]

Concept: a thin edge, like scripts/fetch_papers.py. It reads arguments, sets up logging and
clients, and calls the package. --dry-run lists the papers that would be added and makes no
downloads and no writes. Only the live corpus (data/live/) is ever touched, never the frozen
manifest (ADR 001, ADR 005).
"""

import argparse
from datetime import UTC, datetime, timedelta

from research_agent.config import settings
from research_agent.ingestion.arxiv_client import ArxivClient
from research_agent.ingestion.downloader import make_client
from research_agent.live.feed import plan_live, update_live
from research_agent.observability.logs import bind_request_id, setup_logging

DEFAULT_CATEGORIES = ["cs.CL", "cs.IR", "cs.LG"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--categories",
        nargs="+",
        default=DEFAULT_CATEGORIES,
        help="arXiv categories to search (default: cs.CL cs.IR cs.LG)",
    )
    parser.add_argument("--days", type=int, default=7, help="look back this many days")
    parser.add_argument("--max-results", type=int, default=25, help="cap on papers per run")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list what would be added; no downloads, no writes",
    )
    args = parser.parse_args()

    setup_logging()
    bind_request_id()

    since = datetime.now(UTC) - timedelta(days=args.days)
    client = ArxivClient()

    if args.dry_run:
        papers = plan_live(settings.data_dir, args.categories, since, args.max_results, client)
        print(f"Dry run: {len(papers)} paper(s) would be added")
        for paper in papers:
            print(f"  {paper.key}  {paper.updated.date()}  {paper.title}")
        return

    with make_client() as http:
        report = update_live(
            settings.data_dir,
            args.categories,
            since,
            args.max_results,
            client,
            http,
        )
    print(report.summary())
    for key in report.failed:
        print(f"  failed: {key}")


if __name__ == "__main__":
    main()
