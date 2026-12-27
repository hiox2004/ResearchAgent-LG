"""Check that every quote the real search service returns also passes the research gate.

What: runs the real `ResearchService` (hybrid + rerank over the frozen corpus) on every gold-v2
question, takes each returned quote, and tests it with the same PDF-page check the research
gate uses (`research.verify.make_quote_checker`). It prints how many returned quotes pass.

Why: a review found that search could return a quote (checked only against the stored chunk
text) that the gate then rejected on the PDF page, because the chunk text and the PDF text
differ in spacing, hyphenation, figure text and maths. Two checks that can disagree make the
word "verified" unreliable. This script measures the disagreement on real searches.

How it fits: it uses `build_service()` exactly as the MCP server does, so it needs the local
embedded Qdrant to be free (stop any running server first).

Run: PYTHONIOENCODING=utf-8 uv run python scripts/check_returned_quotes.py
"""

import argparse
import json
import sys

from research_agent.config import ROOT, settings
from research_agent.research.verify import make_quote_checker
from research_agent.service.factory import build_service


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--unchecked",
        action="store_true",
        help="switch the service's own page check off (the behaviour before the review fix)",
    )
    args = parser.parse_args()
    gold = json.loads((ROOT / "evals" / "gold" / "gold_v2.json").read_text(encoding="utf-8"))
    questions = [q["question"] for q in gold["questions"]]
    service = build_service()
    if args.unchecked:
        # Concept: reproduce the old behaviour for a before/after comparison.
        service._quote_ok = None  # noqa: SLF001
    # Concept: the SAME check the gate uses, built independently of the service, so this script
    # does not just re-run the service's own selection logic and agree with itself.
    check = make_quote_checker(settings.data_dir)

    total = passed = 0
    failures: list[tuple[str, str, int, str]] = []
    for question in questions:
        result = service.search(question, k=5)
        for row in result.results:
            e = row.evidence
            total += 1
            if check(e.arxiv_id, e.page, e.quote):
                passed += 1
            else:
                failures.append((question[:60], e.arxiv_id, e.page, e.quote[:100]))

    print(f"questions: {len(questions)}  returned quotes: {total}")
    print(f"pass the gate's PDF-page check: {passed}/{total} ({passed / total:.1%})")
    print(f"fail: {len(failures)}")
    for question, arxiv_id, page, quote in failures[:20]:
        print(f"- {arxiv_id} p{page}: {quote!r}  (question: {question!r})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
