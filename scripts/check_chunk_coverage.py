"""Command-line check: what share of gold quotes survive parsing and chunking?

Usage:  uv run python scripts/check_chunk_coverage.py [--gold evals/gold/gold_v1.json]
"""

import argparse
from pathlib import Path

from research_agent.config import ROOT, settings
from research_agent.evals.chunk_coverage import check_coverage
from research_agent.evals.gold import load_gold
from research_agent.ingestion.build_chunks import load_chunks
from research_agent.ingestion.seeds import SNAPSHOT_VERSION
from research_agent.provenance.corpus_manifest import load_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=ROOT / "evals" / "gold" / "gold_v1.json")
    args = parser.parse_args()

    gold = load_gold(args.gold)
    manifest = load_manifest(settings.data_dir / "corpus_manifest.json", SNAPSHOT_VERSION)
    # Concept: group chunks by paper (any version) so each gold passage can find its page.
    chunks: dict[str, list] = {}
    for key, entry in sorted(manifest.entries.items()):
        chunks.setdefault(entry.arxiv_id, []).extend(load_chunks(settings.data_dir, key))

    report = check_coverage(gold, chunks)
    print(f"gold quotes covered by a chunk: {report.covered}/{report.total} ({report.rate:.1%})")
    for qid, arxiv_id, page, best in report.missing:
        print(f"  MISSING {qid} {arxiv_id} page {page} (best overlap {best:.2f})")


if __name__ == "__main__":
    main()
