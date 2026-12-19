"""Command-line entry point: score the grader on auto-labelled pairs and save a report.

Usage:  uv run python scripts/eval_grader.py --model llama3.2:3b
        uv run python scripts/eval_grader.py --model qwen2.5:3b --limit 60 --seed 0

Concept: a thin edge, the same pattern as run_eval.py. This script only reads arguments,
loads the gold set and the chunk files, builds the pairs, runs the grader and prints a
summary. The logic lives in research_agent.evals.grader_eval, where it is tested. Each
run writes a new JSON file under evals/grader, so earlier results are never overwritten.
"""

import argparse
import sys
from pathlib import Path

from research_agent.config import ROOT, settings
from research_agent.evals.gold import load_gold
from research_agent.evals.grader_eval import (
    build_grader_pairs,
    evaluate_grader,
    write_grader_report,
)
from research_agent.models.llm import OllamaLLM
from research_agent.observability.logs import bind_request_id, setup_logging
from research_agent.provenance.corpus_manifest import load_manifest
from research_agent.retrieval.bm25 import load_corpus_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # None means "use the model in settings", the same default the graph uses.
    parser.add_argument("--model", default=None, help="Ollama model name, e.g. llama3.2:3b")
    # --limit keeps the first N pairs in build order. 0 means all of them. The pairs are
    # built in a fixed order, so the same N always gives the same subset.
    parser.add_argument("--limit", type=int, default=0, help="score only the first N pairs")
    parser.add_argument("--seed", type=int, default=0, help="seed for the negative picks")
    parser.add_argument(
        "--gold", type=Path, default=ROOT / "evals" / "gold" / "gold_v1.json", help="gold set file"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "evals" / "grader", help="where reports go"
    )
    args = parser.parse_args()

    setup_logging()
    bind_request_id()

    gold = load_gold(args.gold)

    # The manifest names the exact PDFs the chunks came from. Its hash goes into the report.
    manifest_path = settings.data_dir / "corpus_manifest.json"
    if not manifest_path.exists():
        sys.exit(f"no corpus manifest at {manifest_path}; run scripts/fetch_papers.py first")
    manifest = load_manifest(manifest_path, snapshot_version=gold.snapshot_version)
    chunks = load_corpus_chunks(settings.data_dir, manifest)

    pairs = build_grader_pairs(gold, chunks, seed=args.seed)
    if args.limit > 0:
        pairs = pairs[: args.limit]
    if not pairs:
        sys.exit("no grader pairs: check that the chunk files exist (scripts/build_chunks.py)")

    llm = OllamaLLM(model=args.model)
    report = evaluate_grader(llm, pairs)
    path = write_grader_report(
        report,
        args.out_dir,
        extra={
            "seed": args.seed,
            "limit": args.limit,
            "gold_version": gold.version,
            "gold_snapshot": gold.snapshot_version,
            "gold_review_status": gold.review_status,
            "corpus_hash": manifest.content_hash(),
        },
    )

    # Concept: labels are automatic, so the numbers are a rough guide, not a verdict. A hard
    # negative may really be relevant (see grader_eval.py), so read these scores with care.
    print(path)
    print(
        f"{report.model} pairs={report.n_pairs} {report.n_by_kind}  "
        f"accuracy={report.accuracy:.3f}  precision={report.precision:.3f}  "
        f"recall={report.recall:.3f}  hard_neg_recall={report.hard_neg_recall:.3f}  "
        f"failures={report.n_failures}  sec/call={report.mean_seconds_per_call:.2f}"
    )


if __name__ == "__main__":
    main()
