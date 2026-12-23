"""Score decision-support answers against their pitfall checklists.

Usage:  uv run python scripts/score_decision.py --template evals/decision/answers_empty.jsonl
        uv run python scripts/score_decision.py --answers my_answers.jsonl --out report.json

Each line of the answers file is one answer:
    {"question_id": "dq01", "answer": "...", "cited_chunks": ["chunk text", ...]}

Concept: a thin edge, the same pattern as run_eval.py. This script reads the files, calls
the scorer in research_agent.evals.decision, prints a table and writes a report. The
scoring rules live in the package, where they are tested. The report repeats the question
set's version and review status, so a score always says how far it can be trusted.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from research_agent.config import ROOT
from research_agent.evals.decision import (
    DecisionSet,
    DecisionSetError,
    aggregate,
    load_decision_set,
    score_answer,
)

DEFAULT_QUESTIONS = ROOT / "evals" / "decision" / "questions.json"

CAVEAT = (
    "Keyword matching is a crude proxy, and the checklists are agent-drafted and not "
    "human-reviewed. Treat these numbers as a pilot readout, not as a result."
)


def write_template(dset: DecisionSet, out: Path) -> None:
    """Write one empty answer line per question, ready to be filled in."""
    lines = [
        json.dumps({"question_id": q.id, "answer": "", "cited_chunks": []}, ensure_ascii=False)
        for q in dset.questions
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_answers(path: Path, dset: DecisionSet) -> list[tuple[str, str, list[str]]]:
    """Read the JSONL answers file. Raises ValueError with the line number on a bad line."""
    known = {q.id for q in dset.questions}
    answers: list[tuple[str, str, list[str]]] = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            row: Any = json.loads(raw)
        except json.JSONDecodeError as err:
            raise ValueError(f"{path}:{number}: not valid JSON ({err})") from err
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number}: each line must be a JSON object")
        qid = row.get("question_id")
        answer = row.get("answer", "")
        chunks = row.get("cited_chunks", [])
        if qid not in known:
            raise ValueError(f"{path}:{number}: unknown question_id {qid!r}")
        if not isinstance(answer, str):
            raise ValueError(f"{path}:{number}: 'answer' must be a string")
        if not isinstance(chunks, list) or not all(isinstance(c, str) for c in chunks):
            raise ValueError(f"{path}:{number}: 'cited_chunks' must be a list of strings")
        answers.append((qid, answer, chunks))
    return answers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--template", type=Path, help="write an empty answers file and stop")
    parser.add_argument("--answers", type=Path, help="JSONL file of answers to score")
    parser.add_argument("--out", type=Path, help="where to write the score report (JSON)")
    args = parser.parse_args(argv)

    try:
        dset = load_decision_set(args.questions)
    except DecisionSetError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    if args.template is not None:
        write_template(dset, args.template)
        print(
            f"wrote empty answers template for {len(dset.questions)} questions to {args.template}"
        )
        return 0

    if args.answers is None or args.out is None:
        parser.error("--answers and --out are both required unless --template is given")

    try:
        answers = read_answers(args.answers, dset)
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    by_id = {q.id: q for q in dset.questions}
    scores = [score_answer(by_id[qid], text, chunks) for qid, text, chunks in answers]
    summary = aggregate(scores)

    report = {
        "questions_version": dset.version,
        "review_status": dset.review_status,
        "caveat": CAVEAT,
        "answers_file": str(args.answers),
        "aggregate": summary.model_dump(),
        "answers": [
            {
                **score.model_dump(),
                "n_items": len(by_id[score.question_id].checklist),
            }
            for score in scores
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{'question':<10}{'answer#':>8}{'hit':>8}{'supported':>11}")
    for n, score in enumerate(scores, start=1):
        total = len(score.items)
        hits = sum(i.hit for i in score.items)
        supported = sum(i.supported for i in score.items)
        print(f"{score.question_id:<10}{n:>8}{f'{hits}/{total}':>8}{f'{supported}/{total}':>11}")
    print(
        f"\n{summary.n_answers} answers: mean coverage {summary.mean_coverage:.3f}, "
        f"mean supported coverage {summary.mean_supported_coverage:.3f}"
    )
    print(f"report: {args.out}")
    print(CAVEAT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
