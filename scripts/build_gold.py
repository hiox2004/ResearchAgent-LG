"""Command-line entry point: merge drafted questions into a versioned gold file.

Usage:
    uv run python scripts/build_gold.py                      # gold-v1 (the original layout)
    uv run python scripts/build_gold.py --version gold-v2 --subdir v2 --assign-splits \
        --review-status "drafted and audited by agents ...; not human-reviewed"

Concept: a thin edge. It finds the draft_*.jsonl files and the reviewer's verdicts in one
folder, calls build_gold(), prints a full account of what was dropped and why, and only
writes the gold file if enough questions survived. gold-v1 inputs live directly in
evals/gold/; gold-v2 inputs live in evals/gold/v2/ so the two sets never mix. The output
always goes to evals/gold/<version>.json (gold-v2 -> gold_v2.json).
"""

import argparse
import json
import sys
from collections import Counter

from research_agent.config import ROOT
from research_agent.evals.gold_build import (
    REVIEW_STATUS,
    SPLIT_SEED,
    assign_splits,
    build_gold,
    to_gold_set,
)
from research_agent.ingestion.seeds import SNAPSHOT_VERSION

GOLD_DIR = ROOT / "evals" / "gold"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-questions", type=int, default=30)
    parser.add_argument("--version", default="gold-v1")
    parser.add_argument("--subdir", default="", help="folder under evals/gold with the inputs")
    parser.add_argument("--review-status", default=REVIEW_STATUS)
    parser.add_argument(
        "--assign-splits", action="store_true", help="add a seeded dev/test split"
    )
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()

    in_dir = GOLD_DIR / args.subdir if args.subdir else GOLD_DIR
    drafts = sorted(in_dir.glob("draft_*.jsonl"))
    if not drafts:
        sys.exit(f"no draft_*.jsonl files in {in_dir}")

    # Verdicts from every review_*.jsonl, one {"id", "verdict"} object per line. A later
    # line for the same id (a second review round) overrides an earlier one.
    verdicts: dict[str, str] = {}
    for path in sorted(in_dir.glob("review_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                verdicts[row["id"]] = row["verdict"]

    report = build_gold(drafts, verdicts or None)

    print(f"drafted: {report.drafted}   kept: {len(report.kept)}")
    for reason, count in report.rejected.most_common():
        print(f"  rejected ({count}): {reason}")
    print("kept by type:", dict(Counter(q.qtype for q in report.kept)))

    if len(report.kept) < args.min_questions:
        sys.exit(f"only {len(report.kept)} questions survived; need {args.min_questions}")

    questions = assign_splits(report.kept, seed=args.split_seed) if args.assign_splits else None
    if questions is not None:
        print("split:", dict(Counter(q.split for q in questions)))
        by = Counter((q.qtype, q.split) for q in questions)
        print("split by type:", {k: v for k, v in sorted(by.items())})
    gold = to_gold_set(
        report, args.version, SNAPSHOT_VERSION, args.review_status, questions=questions
    )
    out = GOLD_DIR / f"{args.version.replace('-', '_')}.json"
    out.write_text(gold.model_dump_json(indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
