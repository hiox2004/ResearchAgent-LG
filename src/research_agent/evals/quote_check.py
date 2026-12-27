"""Quote checking: is a gold answer's quote really on the page it claims?

What: `normalize` turns text into a canonical form (same words, same spacing, same
case, no ligatures or curly quotes). `verify_quote` checks one quote against one
page of a PDF. `find_quote_pages` lists every page that contains a quote. Why: a gold
question is only useful if its answer can be found in the paper. A quote copied from
a PDF comes out with ligatures ("ﬁ"), line-break hyphens and odd spacing, so a plain
string comparison would reject correct quotes. Normalizing both sides first makes the
check fair. Each page is read in two orders (by line and by paragraph block), because
line order interleaves the columns of a two-column paper; see `_cached_page_texts`.
Until gold-v2 only line order was used, which silently rejected any quote that wrapped
inside one column and biased the gold set toward single-column papers. How it fits:
the gold-set builder calls verify_quote once per question, so the page text is cached
(see `_cached_page_texts`) to avoid reparsing the PDF.
"""

import functools
from pathlib import Path

from research_agent.ingestion.pdf_text import page_block_texts, page_texts
from research_agent.provenance.quote_match import MIN_QUOTE_CHARS, normalize
from research_agent.provenance.quote_match import contains as _contains


@functools.lru_cache(maxsize=128)
def _cached_page_texts(pdf_path_str: str) -> tuple[tuple[str, ...], ...]:
    """Read and normalize all pages of one PDF, once per path per process.

    Each page is a tuple of its readings: line order first, then block (paragraph) order.
    """
    # Concept: lru_cache. Decorating a function remembers its result for each argument
    # value. The verifier is called once per question, and every call would otherwise
    # reparse the same PDF. The key must be hashable, so we key on the path as a string
    # and return tuples (a list would be mutable and could be changed by a caller).
    # Normalizing here, once, also means each later check is a plain substring test.
    # Concept: two reading orders of the same page. Line order interleaves the two
    # columns of a two-column paper, so a quote that wraps over lines inside one column
    # is only contiguous in block order (see pdf_text.page_block_texts). Accepting either
    # reading is not more lenient about *what* is on the page: the quote must still be
    # copied verbatim from that page; it only stops the column layout from hiding it.
    path = Path(pdf_path_str)
    by_lines = page_texts(path)
    by_blocks = page_block_texts(path)
    return tuple(
        (normalize(lines), normalize(blocks))
        for lines, blocks in zip(by_lines, by_blocks, strict=True)
    )


def _contains_any(page_readings: tuple[str, ...], normalized_quote: str) -> bool:
    """True if the quote is in any reading (line order or block order) of the page."""
    return any(_contains(text, normalized_quote) for text in page_readings)


def verify_quote(pdf_path: Path, page: int, quote: str) -> bool:
    """True if the quote appears on the given page (1-based) of the PDF."""
    normalized_quote = normalize(quote)
    # An empty quote would match every page, so it is never evidence.
    # A very short one is also rejected: see MIN_QUOTE_CHARS for why.
    if len(normalized_quote) < MIN_QUOTE_CHARS:
        return False

    pages = _cached_page_texts(str(pdf_path))
    # Concept: 1-based pages. Humans count pages from 1, but the list is indexed from 0,
    # so page N is at index N - 1. Checking the range first avoids an IndexError and
    # also rejects page 0 and negative numbers, which index from the end in Python.
    if not 1 <= page <= len(pages):
        return False
    return _contains_any(pages[page - 1], normalized_quote)


def find_quote_pages(pdf_path: Path, quote: str) -> list[int]:
    """Return every page (1-based) whose text contains the quote, in page order."""
    normalized_quote = normalize(quote)
    # Same rule as verify_quote: a short quote matches too many pages to be useful.
    if len(normalized_quote) < MIN_QUOTE_CHARS:
        return []
    # enumerate(start=1) numbers the pages from 1 while walking the list, so the
    # returned numbers are already in the 1-based form humans use.
    return [
        number
        for number, text in enumerate(_cached_page_texts(str(pdf_path)), start=1)
        if _contains_any(text, normalized_quote)
    ]
