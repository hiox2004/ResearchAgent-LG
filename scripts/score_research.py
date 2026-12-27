"""Score a research run file against the multi-step question set.

What: a command-line tool. It reads a JSONL run file (one line per question and arm), checks
every finding's quote against the frozen corpus PDF page, and prints a markdown table to
stdout. With --out it also writes the same numbers as JSON. Why: the harness claim is that
it finds more of a multi-step question's facts per token than a plain search. This tool is
the scoreboard for that claim, and it refuses to count quotes that are not on the page.
How it fits: it is a thin wrapper. The scoring logic lives in
research_agent.evals.research_score; this file supplies the real verifier (verify_quote on
the PDF found by pdf_for_arxiv_id) and handles the files.

Usage:
    uv run python scripts/score_research.py --runs data/runs/research/run1.jsonl
    uv run python scripts/score_research.py --runs run1.jsonl --out scores.json --resamples 2000

Run file line format:
    {"question_id": "r01", "arm": "baseline"|"harness",
     "findings": [{"arxiv_id": "...", "page": 3, "quote": "...", "claim": "..."}],
     "tool_calls": 4, "out_chars": 12000}
"""

import argparse
import json
import sys
from pathlib import Path

from research_agent.config import ROOT
from research_agent.evals.quote_check import verify_quote
from research_agent.evals.research_score import (
    VALID_ARMS,
    load_questions,
    load_runs,
    render_markdown,
    report_to_dict,
    score_runs,
)
from research_agent.ingestion.pdf_text import pdf_for_arxiv_id

DEFAULT_QUESTIONS = ROOT / "evals" / "research" / "questions.json"


def real_verifier(arxiv_id: str, page: int, quote: str) -> bool:
    """True if the quote is on the page of the paper's PDF. A missing PDF counts as unverified."""
    # Concept: fail closed. If the PDF is not on this machine, or the page does not exist, the
    # finding is treated as unverified. Nothing is scored on trust.
    try:
        pdf = pdf_for_arxiv_id(arxiv_id)
    except FileNotFoundError:
        return False
    return verify_quote(pdf, page, quote)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score a multi-step research run file.")
    parser.add_argument("--runs", type=Path, required=True, help="JSONL run file")
    parser.add_argument(
        "--questions", type=Path, default=DEFAULT_QUESTIONS, help="research question file"
    )
    parser.add_argument("--out", type=Path, default=None, help="also write the JSON report here")
    parser.add_argument(
        "--resamples", type=int, default=1000, help="bootstrap resamples for the 95%% interval"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    # Concept: console encoding. Quotes from papers contain symbols such as "§" or ligatures;
    # printing them on a Windows console should not crash the report halfway through.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)

    questions = load_questions(args.questions)
    records = load_runs(args.runs)
    unknown = sorted({r.question_id for r in records} - set(questions))
    if unknown:
        print(f"error: run file has unknown question ids: {unknown}", file=sys.stderr)
        return 2

    report = score_runs(
        questions, records, real_verifier, arms=VALID_ARMS, n_resamples=args.resamples
    )
    print(render_markdown(report, questions))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report_to_dict(report), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
