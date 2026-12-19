"""Paired comparison of two eval runs: did B really beat A on the same questions?

Usage:  uv run python scripts/compare_runs.py <run_dir_A> <run_dir_B>

Concept: paired bootstrap. Two retrievers answer the SAME questions, so for each question
we take the difference in score (B minus A) and bootstrap those differences. Questions that
are hard for both retrievers cancel out, which makes this far more sensitive than comparing
two overlapping intervals side by side. If the interval of the mean difference excludes 0,
the improvement is unlikely to be luck on this question set.
"""

import json
import sys
from pathlib import Path

from research_agent.evals.metrics import bootstrap_ci

FIELDS = (("recall", "recall"), ("mrr", "rr"), ("ndcg", "ndcg"))


def load_rows(run_dir: Path) -> dict[str, dict]:
    lines = (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return {row["id"]: row for row in map(json.loads, lines)}


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
    a, b = load_rows(a_dir), load_rows(b_dir)
    if a.keys() != b.keys():
        sys.exit("runs were scored on different questions; they cannot be paired")
    print(f"B - A over {len(a)} paired questions  (A={a_dir.name}, B={b_dir.name})")
    for label, field in FIELDS:
        diffs = [b[q][field] - a[q][field] for q in sorted(a)]
        mean, low, high = bootstrap_ci(diffs)
        verdict = "significant" if low > 0 or high < 0 else "not significant"
        print(f"  {label:7s} diff={mean:+.3f}  95% CI [{low:+.3f}, {high:+.3f}]  {verdict}")


if __name__ == "__main__":
    main()
