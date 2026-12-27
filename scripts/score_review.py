"""Count a filled human review of gold questions and print the results with error bars.

What: a command-line tool. It reads a filled REVIEW_30.md (written by make_review_pack.py
and ticked by a person), counts the questions reviewed, the ok / fix / drop verdicts, the
acceptance rate with a 95% Wilson interval, the pass rate of each check Q1 to Q4, and the
ids marked fix or drop with their notes. Why: the review is only useful if its result is
counted the same way every time, and the uncertainty is shown next to the number. How it
fits: it is a thin wrapper. The parsing and statistics live in
research_agent.evals.review_score; this file reads the file and prints the report. An
unfilled file is not an error: it prints how to count a question and exits 0.

Usage:
    uv run python scripts/score_review.py
    uv run python scripts/score_review.py --review evals/gold/REVIEW_30.md
"""

import argparse
import sys
from pathlib import Path

from research_agent.config import ROOT
from research_agent.evals.review_score import format_report, parse_review, summarize

DEFAULT_REVIEW = ROOT / "evals" / "gold" / "REVIEW_30.md"


def main(argv: list[str] | None = None) -> int:
    # Concept: UTF-8 output, so quotes with symbols print on a Windows console too.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Summarise a filled gold review file.")
    parser.add_argument(
        "--review",
        type=Path,
        default=DEFAULT_REVIEW,
        help=f"review file to read (default {DEFAULT_REVIEW})",
    )
    args = parser.parse_args(argv)

    if not args.review.exists():
        print(f"error: review file not found: {args.review}", file=sys.stderr)
        return 2
    text = args.review.read_text(encoding="utf-8")
    summary = summarize(parse_review(text))
    print(format_report(summary, str(args.review)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
