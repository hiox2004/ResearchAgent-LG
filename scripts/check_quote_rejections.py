"""Measure how often the server's own quotes fail the PDF quote check, and why.

What: loads the stored chunks (all of them, or a seeded random sample), builds a quote
from each chunk with `select_quote` (the same function the server uses), then runs
`verify_quote` on that quote against the chunk's paper and page. It prints how many
were checked, how many were rejected, the rejection rate, the first 25 rejected cases,
and a count per guessed cause for every rejected case.
Why: a review found that some quotes the server picks are rejected by the PDF check
(for example a hyphen plus a line break). The matcher was fixed for one such case; this
script measures how many rejections are still left and what kind they are.
How it fits: it sits beside check_chunk_coverage.py and check_citations.py. It reads the
corpus manifest and chunk files, uses graph/evidence.py for the quote, and evals/quote_check.py
for the verdict. The cause guess is only a heuristic label (see `categorize`), not a verdict.

Usage:  PYTHONIOENCODING=utf-8 uv run python scripts/check_quote_rejections.py \
            --sample 1500 --seed 0
"""

import argparse
import functools
import random
import re
from collections import Counter
from pathlib import Path

from research_agent.config import settings
from research_agent.evals.quote_check import verify_quote
from research_agent.graph.evidence import select_quote
from research_agent.ingestion.build_chunks import load_chunks
from research_agent.ingestion.pdf_text import page_block_texts, page_texts, pdf_for_arxiv_id
from research_agent.ingestion.seeds import SNAPSHOT_VERSION
from research_agent.provenance.corpus_manifest import load_manifest
from research_agent.schemas import Chunk

# How many rejected cases to print in full. The per-cause counts always cover every case.
SHOWN_CASES = 25
# How many characters of each quote to print.
QUOTE_PREVIEW_CHARS = 120
# Share of non-alphanumeric, non-space characters above which a quote counts as math or symbols.
SYMBOL_SHARE = 0.15
# The question passed to select_quote. The server picks the quote using the user's question,
# which this measurement does not have. An empty question has no overlapping words, so
# select_quote takes its documented fallback: the chunk start, cut to the length limit.
NO_QUESTION = ""


def categorize(quote: str, page_text: str) -> str:
    """Return a one-word guess at why a quote was rejected. Checks run in this order.

    - 'figure-or-table-caption': the quote contains "Figure " or "Table ".
    - 'math-or-symbols': more than 15 percent of its characters are neither letters, digits
      nor spaces.
    - 'spacing-or-hyphen': after removing every non-alphanumeric character from both the quote
      and the page, the quote is still inside the page. So only spacing or hyphens differ.
    - 'other': none of the above.
    """
    # Concept: a pure function. It only looks at its two strings and returns a label, so it
    # can be tested with made-up text and no PDF. The caller decides what to do with the label.
    if "Figure " in quote or "Table " in quote:
        return "figure-or-table-caption"
    if quote and sum(1 for c in quote if not c.isalnum() and not c.isspace()) / len(quote) > (
        SYMBOL_SHARE
    ):
        return "math-or-symbols"
    # Concept: squashing. Keeping only letters and digits turns "Lucene- BM25", "Lucene-BM25"
    # and "lucene bm25" into the same string, so differences in spacing and hyphens vanish.
    squashed_quote = _squash(quote)
    if squashed_quote and squashed_quote in _squash(page_text):
        return "spacing-or-hyphen"
    return "other"


def _squash(text: str) -> str:
    """Lowercase the text and keep only its letters and digits, in order."""
    return "".join(c for c in text.lower() if c.isalnum())


@functools.lru_cache(maxsize=128)
def _page_readings(pdf_path_str: str) -> tuple[tuple[str, str], ...]:
    """Return (line-order text, block-order text) for every page of one PDF, cached per path."""
    # Concept: the same cache idea as evals/quote_check.py. Many chunks come from one paper,
    # and the PDF should be parsed once, not once per chunk.
    path = Path(pdf_path_str)
    return tuple(zip(page_texts(path), page_block_texts(path), strict=True))


def _page_text_for_categorize(pdf_path: Path, page: int) -> str:
    """Both readings of one page joined with a newline, for the spacing check."""
    readings = _page_readings(str(pdf_path))
    if not 1 <= page <= len(readings):
        return ""
    return "\n".join(readings[page - 1])


def _load_chunks_all(data_dir: Path) -> list[Chunk]:
    """Read every chunk of every paper in the manifest, in manifest order."""
    manifest = load_manifest(data_dir / "corpus_manifest.json", SNAPSHOT_VERSION)
    chunks: list[Chunk] = []
    for key in sorted(manifest.entries):
        chunks.extend(load_chunks(data_dir, key))
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=1500, help="chunks to check; 0 = all")
    parser.add_argument("--seed", type=int, default=0, help="seed for the random sample")
    parser.add_argument(
        "--checked",
        action="store_true",
        help="pick quotes with the page check (what the service now does) instead of unchecked",
    )
    args = parser.parse_args()

    data_dir = settings.data_dir
    chunks = _load_chunks_all(data_dir)
    # Concept: a seeded sample. random.Random(seed) gives the same sample on every run with
    # the same seed, so a rerun measures the same chunks and the numbers can be compared.
    if args.sample > 0 and args.sample < len(chunks):
        chunks = random.Random(args.seed).sample(chunks, args.sample)

    checked = 0
    rejected: list[tuple[Chunk, str, str]] = []
    causes: Counter[str] = Counter()
    skipped_no_pdf = 0

    for chunk in chunks:
        try:
            pdf_path = pdf_for_arxiv_id(chunk.arxiv_id, data_dir)
        except FileNotFoundError:
            # Without a PDF there is no verdict, so the chunk is not counted either way.
            skipped_no_pdf += 1
            continue
        # Concept: the quote the server would produce for this chunk, built by the same function.
        # With --checked the page check is passed in, as the service now does, so the quote is
        # chosen among candidates that really are on the page.
        accept = None
        if args.checked:

            def accept(q: str, pdf: Path = pdf_path, page: int = chunk.page) -> bool:
                return verify_quote(pdf, page, q)

        quote = select_quote(chunk.text, NO_QUESTION, accept=accept)
        checked += 1
        if verify_quote(pdf_path, chunk.page, quote):
            continue
        cause = categorize(quote, _page_text_for_categorize(pdf_path, chunk.page))
        causes[cause] += 1
        rejected.append((chunk, quote, cause))

    rate = len(rejected) / checked if checked else 0.0
    print(f"chunks loaded: {len(chunks)}  (sample={args.sample}, seed={args.seed})")
    print(f"skipped, no PDF on disk: {skipped_no_pdf}")
    print(f"total checked: {checked}")
    print(f"number rejected: {len(rejected)}")
    print(f"rejection rate: {rate:.1%}")

    print(f"\nfirst {min(SHOWN_CASES, len(rejected))} rejected cases:")
    for chunk, quote, cause in rejected[:SHOWN_CASES]:
        # Concept: one line per case. Newlines inside a quote are shown as spaces.
        preview = re.sub(r"\s+", " ", quote)[:QUOTE_PREVIEW_CHARS]
        print(f"- arxiv_id={chunk.arxiv_id} page={chunk.page} cause={cause}")
        print(f"    quote: {preview!r}")

    print("\nrejected cases per cause (all):")
    for cause in ("figure-or-table-caption", "math-or-symbols", "spacing-or-hyphen", "other"):
        print(f"  {cause}: {causes.get(cause, 0)}")


if __name__ == "__main__":
    main()
