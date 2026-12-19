"""Print the text of chosen pages of one paper, so a human can write gold questions.

What: a command-line tool. Given an arXiv id, it finds the paper's PDF in the corpus
and prints the requested pages, each under a header line. Why: when writing a gold
question, you need to read the exact wording on the page, and the quote you record
must be copied from there. How it fits: it is a thin wrapper. The lookup lives in
research_agent.ingestion.pdf_text (pdf_for_arxiv_id, page_texts), so this file only
parses arguments and prints.

Usage:
    uv run python scripts/show_pages.py 2005.11401
    uv run python scripts/show_pages.py 2005.11401 --pages 1-3 --max-chars 6000
    uv run python scripts/show_pages.py 2005.11401 --pages 1,4,7
    uv run python scripts/show_pages.py 2212.10496 --pages 3 --order blocks

Use --order blocks for two-column papers: line order interleaves the two columns, block
order keeps each paragraph together (and is how the chunker and quote checker read it).
"""

import argparse
import sys
from pathlib import Path

from research_agent.ingestion.pdf_text import page_block_texts, page_texts, pdf_for_arxiv_id

# Pages shown when --pages is not given: the title and abstract are usually on page 1
# and the introduction starts on page 2, which is enough to write most questions.
DEFAULT_PAGES = "1-2"


def parse_pages(spec: str) -> list[int]:
    """Turn '3', '1-3' or '1,4,7' (or a mix such as '1-2,5') into a sorted list of pages."""
    pages: set[int] = set()
    # Concept: split on commas first, then treat each piece as either one number or a
    # range. A set removes duplicates, so "1-3,2" gives 1, 2, 3 once each.
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start, end = int(start_text), int(end_text)
            if start > end:
                raise argparse.ArgumentTypeError(f"bad page range {part!r}: start after end")
            pages.update(range(start, end + 1))
        else:
            pages.add(int(part))
    if not pages or min(pages) < 1:
        raise argparse.ArgumentTypeError(f"pages must start at 1 or later: {spec!r}")
    return sorted(pages)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Print pages of a paper's PDF as text.")
    parser.add_argument("arxiv_id", help="arXiv id without version, e.g. 2005.11401")
    parser.add_argument(
        "--pages",
        default=None,
        help=f"pages to show: '3', '1-3' or '1,4,7' (default {DEFAULT_PAGES})",
    )
    # Concept: truncation. A full page can be several thousand characters. The limit
    # keeps the output readable in a terminal. Use a larger value to see a whole page.
    parser.add_argument(
        "--max-chars",
        type=int,
        default=6000,
        help="cut each page's text after this many characters (default 6000)",
    )
    parser.add_argument(
        "--order",
        choices=["lines", "blocks"],
        default="lines",
        help="reading order: 'lines' (default) or 'blocks' (paragraphs; best for two columns)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    # Concept: console encoding. PDFs contain symbols such as "⋆" or "→". Windows
    # consoles often default to cp1252, which cannot encode them, and print would crash
    # halfway through a page. Asking for UTF-8 with errors="replace" prints what it can
    # and shows "?" for the rest, so one odd glyph never hides the page.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)

    pdf_path: Path = pdf_for_arxiv_id(args.arxiv_id)
    texts = page_block_texts(pdf_path) if args.order == "blocks" else page_texts(pdf_path)
    total = len(texts)

    if args.pages is None:
        # Concept: a default that is safe for any paper. A one-page PDF should still
        # print, so the default list is clipped to the pages that exist.
        requested = [p for p in parse_pages(DEFAULT_PAGES) if p <= total]
    else:
        try:
            requested = parse_pages(args.pages)
        except argparse.ArgumentTypeError as err:
            print(f"error: {err}", file=sys.stderr)
            return 2

    for number in requested:
        # Concept: the header line makes the output easy to search. Copy the quote from
        # between two headers, and you always know which page it came from.
        print(f"=== {args.arxiv_id} page {number} ===")
        if number > total:
            print(f"(out of range: this PDF has {total} pages)")
            continue
        text = texts[number - 1]
        print(text[: args.max_chars])
        if len(text) > args.max_chars:
            print(f"... [truncated at {args.max_chars} of {len(text)} characters]")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
