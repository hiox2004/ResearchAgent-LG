"""Command-line entry point: one full live cycle, fetch new papers then index them.

Usage:  uv run python scripts/live_cycle.py [--categories cs.CL cs.IR cs.LG] [--days 7]
                                             [--max-results 25] [--dry-run]

Concept: a thin edge, like scripts/update_live.py. It parses arguments, sets up logging, and
calls run_cycle() from the package, which does the real work and is tested there. This is the
script a daily scheduler runs (see Doc/LIVE.md). --dry-run lists the papers that would be added
and touches nothing: no downloads, no writes, no indexing. Only data/live/ is ever changed,
never the frozen manifest (ADR 001, ADR 005).
"""

import argparse
from datetime import UTC, datetime, timedelta

from research_agent.config import settings
from research_agent.ingestion.arxiv_client import ArxivClient
from research_agent.live.cycle import run_cycle
from research_agent.live.feed import plan_live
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
        help="list what would be added; no downloads, no writes, no indexing",
    )
    args = parser.parse_args()

    setup_logging()
    bind_request_id()

    if args.dry_run:
        since = datetime.now(UTC) - timedelta(days=args.days)
        papers = plan_live(
            settings.data_dir, args.categories, since, args.max_results, ArxivClient()
        )
        print(f"Dry run: {len(papers)} paper(s) would be added, and indexing would follow")
        for paper in papers:
            print(f"  {paper.key}  {paper.updated.date()}  {paper.title}")
        return

    # Concept: one call does the whole cycle. run_cycle decides for itself whether indexing is
    # needed, so this script has no branching of its own beyond the dry run above.
    report = run_cycle(
        settings.data_dir,
        categories=args.categories,
        days=args.days,
        max_results=args.max_results,
    )
    print(report.summary())
    for key in report.failed:
        print(f"  failed: {key}")
    if report.stamp:
        print(f"stamp: {report.stamp}")


if __name__ == "__main__":
    main()
