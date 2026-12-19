"""Command-line entry point: merge drafted questions into evals/gold/gold_v1.json.

Usage:  uv run python scripts/build_gold.py [--min-questions 30]

Concept: a thin edge. It finds the draft_*.jsonl files and the reviewer's verdicts, calls
build_gold(), prints a full account of what was dropped and why, and only writes the gold
file if enough questions survived.
"""

import argparse
import json
import sys

from research_agent.config import ROOT
from research_agent.evals.gold_build import build_gold, to_gold_set
from research_agent.ingestion.seeds import SNAPSHOT_VERSION

GOLD_DIR = ROOT / "evals" / "gold"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-questions", type=int, default=30)
    parser.add_argument("--version", default="gold-v1")
    args = parser.parse_args()

    drafts = sorted(GOLD_DIR.glob("draft_*.jsonl"))
    if not drafts:
        sys.exit(f"no draft_*.jsonl files in {GOLD_DIR}")

    # Verdicts from every review_*.jsonl, one {"id", "verdict"} object per line.
    verdicts: dict[str, str] = {}
    for path in sorted(GOLD_DIR.glob("review_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                verdicts[row["id"]] = row["verdict"]

    report = build_gold(drafts, verdicts or None)

    print(f"drafted: {report.drafted}   kept: {len(report.kept)}")
    for reason, count in report.rejected.most_common():
        print(f"  rejected ({count}): {reason}")
    by_type: dict[str, int] = {}
    for q in report.kept:
        by_type[q.qtype] = by_type.get(q.qtype, 0) + 1
    print("kept by type:", by_type)

    if len(report.kept) < args.min_questions:
        sys.exit(f"only {len(report.kept)} questions survived; need {args.min_questions}")

    gold = to_gold_set(report, args.version, SNAPSHOT_VERSION)
    out = GOLD_DIR / f"{args.version.replace('-', '_')}.json"
    out.write_text(gold.model_dump_json(indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
