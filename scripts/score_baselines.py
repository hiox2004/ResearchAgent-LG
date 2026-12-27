"""Score baseline answers (service, LLM alone, LLM with web search) by their citations.

What: a command-line tool. Mode 1 (default) reads a JSONL run file, checks every citation against
the real corpus, and prints a markdown table to stdout; with --out it also writes JSON. Mode 2
(--generate-service-runs) asks our real search service each gold question and writes the
`service` arm lines in the same run format. Why: the claim is that a citation from our service
can be trusted more than one a model writes alone or from a web search, and this tool is the
scoreboard for it. How it fits: the scoring logic lives in research_agent.evals.baseline_score;
this file supplies the real verifiers (the PDF page check via verify_quote, the any-page check
via find_quote_pages, and the corpus manifest for in_corpus) and handles the files.

Usage:
    uv run python scripts/score_baselines.py --runs data/runs/baselines/run1.jsonl
    uv run python scripts/score_baselines.py --runs run1.jsonl \
        --questions-file ids.json --out s.json
    uv run python scripts/score_baselines.py --generate-service-runs out.jsonl \
        --questions-file ids.json

Run line format (one JSON object per line):
    {"question_id": "n060", "arm": "service"|"llm_alone"|"llm_web",
     "citations": [{"arxiv_id": "2308.00352", "page": 7, "quote": "..."}]}
"""

import argparse
import json
import sys
from pathlib import Path

from research_agent.config import ROOT
from research_agent.evals.baseline_score import (
    BaselineRun,
    Citation,
    load_baseline_runs,
    render_markdown,
    report_to_dict,
    run_to_json_line,
    score_baselines,
)
from research_agent.evals.gold import GoldQuestion, load_gold
from research_agent.evals.quote_check import find_quote_pages, verify_quote
from research_agent.ingestion.pdf_text import pdf_for_arxiv_id
from research_agent.ingestion.seeds import SNAPSHOT_VERSION
from research_agent.provenance.corpus_manifest import load_manifest

DEFAULT_GOLD = ROOT / "evals" / "gold" / "gold_v2.json"
DEFAULT_MANIFEST = ROOT / "data" / "corpus_manifest.json"
# Concept: the service is asked for the same number of results as the evaluation reads.
SERVICE_K = 5


def real_page_check(arxiv_id: str, page: int, quote: str) -> bool:
    """True if the quote is on the given page of the paper's PDF. A missing PDF is unverified."""
    # Concept: fail closed. No PDF on this machine means the citation is not verified, so a
    # baseline is never scored on trust.
    try:
        pdf = pdf_for_arxiv_id(arxiv_id)
    except FileNotFoundError:
        return False
    return verify_quote(pdf, page, quote)


def real_anywhere_check(arxiv_id: str, quote: str) -> bool:
    """True if the quote is on any page of the paper's PDF (a soft metric)."""
    try:
        pdf = pdf_for_arxiv_id(arxiv_id)
    except FileNotFoundError:
        return False
    return bool(find_quote_pages(pdf, quote))


def manifest_ids(path: Path) -> frozenset[str]:
    """The arXiv ids in the corpus manifest. A missing manifest gives an empty set."""
    manifest = load_manifest(path, SNAPSHOT_VERSION)
    return frozenset(entry.arxiv_id for entry in manifest.entries.values())


def restrict_questions(
    gold_questions: dict[str, GoldQuestion], ids_file: Path | None
) -> dict[str, GoldQuestion]:
    """Keep only the questions named in a JSON list of ids (or all of them if no file)."""
    if ids_file is None:
        return gold_questions
    wanted = json.loads(ids_file.read_text(encoding="utf-8"))
    if not isinstance(wanted, list) or not all(isinstance(i, str) for i in wanted):
        raise ValueError(f"{ids_file}: expected a JSON list of question id strings")
    unknown = sorted(set(wanted) - set(gold_questions))
    if unknown:
        raise ValueError(f"{ids_file}: unknown question ids {unknown}")
    keep = set(wanted)
    return {qid: q for qid, q in gold_questions.items() if qid in keep}


def generate_service_runs(out: Path, questions: list[GoldQuestion]) -> int:
    """Ask the real search service each question; write `service` arm lines. Returns the count."""
    # Concept: the import is inside the function. Building the service opens the vector store,
    # so importing this script (for tests or --help) must not touch it.
    from research_agent.service.factory import build_service

    service = build_service()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for question in questions:
            result = service.search(question.question, k=SERVICE_K)
            # Concept: every returned evidence item is one citation, valid or not. The scorer
            # decides validity, so the service's own check cannot hide a bad citation.
            citations = tuple(
                Citation(
                    arxiv_id=row.evidence.arxiv_id,
                    page=row.evidence.page,
                    quote=row.evidence.quote,
                )
                for row in result.results
            )
            line = run_to_json_line(
                BaselineRun(question_id=question.id, arm="service", citations=citations)
            )
            handle.write(line + "\n")
    return len(questions)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score baseline answers by their citations.")
    parser.add_argument("--runs", type=Path, help="JSONL run file to score")
    parser.add_argument(
        "--questions-file",
        type=Path,
        default=None,
        help="JSON list of question ids to restrict to (optional)",
    )
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD, help="gold question set")
    parser.add_argument("--out", type=Path, default=None, help="also write the JSON report here")
    parser.add_argument(
        "--resamples", type=int, default=1000, help="bootstrap resamples for the 95%% interval"
    )
    parser.add_argument(
        "--generate-service-runs",
        type=Path,
        default=None,
        metavar="OUT.jsonl",
        help="ask the real service the gold questions and write the service arm here",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    # Concept: console encoding. Quotes contain symbols such as ligatures; a Windows console
    # should not crash the report halfway through.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)

    gold = {q.id: q for q in load_gold(args.gold).questions}
    selected = restrict_questions(gold, args.questions_file)

    if args.generate_service_runs is not None:
        if args.questions_file is None:
            parser.error("--generate-service-runs needs --questions-file")
        count = generate_service_runs(args.generate_service_runs, list(selected.values()))
        print(f"wrote {count} service runs to {args.generate_service_runs}")
        return 0

    if args.runs is None:
        parser.error("--runs is required unless --generate-service-runs is given")
    runs = [r for r in load_baseline_runs(args.runs) if r.question_id in selected]
    unknown = sorted({r.question_id for r in runs} - set(selected))
    if unknown:
        print(f"error: run file has unknown question ids: {unknown}", file=sys.stderr)
        return 2

    ids = manifest_ids(DEFAULT_MANIFEST)
    report = score_baselines(
        selected,
        runs,
        real_page_check,
        real_anywhere_check,
        lambda arxiv_id: arxiv_id in ids,
        n_resamples=args.resamples,
    )
    print(render_markdown(report))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report_to_dict(report), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
