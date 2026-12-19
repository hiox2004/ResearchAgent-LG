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
import re
import unicodedata
from pathlib import Path

from research_agent.ingestion.pdf_text import page_block_texts, page_texts

# Concept: minimum length. A quote of two or three words (for example "the model")
# appears on almost every page, so finding it proves nothing. Requiring 20 normalized
# characters keeps only quotes specific enough to be real evidence.
MIN_QUOTE_CHARS = 20

# Concept: a regex for a hyphen that ends a line. PDFs break long words with a hyphen
# at the line end ("inter-" then "national"). The lookahead (?=[a-z]) only joins the
# two halves when the next character is a lowercase letter. That is the usual case for
# a broken word. A real compound split across lines, such as "state-of-" followed by
# "the-art", keeps its hyphen when the next word starts with a capital, and for an
# uppercase or digit start we leave the hyphen alone too.
# Tradeoff: a real hyphenated word broken at its hyphen (for example "retrieval-" then
# "augmented") is also joined, giving "retrievalaugmented". We accept that, because
# breaking at a hyphen is far more common than a genuine hyphen at a line end, and
# a quote that runs over such a line can still be matched by its other words.
_LINE_BREAK_HYPHEN = re.compile(r"-\s*\n\s*(?=[a-z])")

# Concept: curly quotes and dashes. PDFs (and word processors) store typographic
# quotes and dashes, but a person typing a quote uses straight ones. Mapping both to
# the plain form makes them compare equal.
_PUNCT_MAP = str.maketrans(
    {
        "\u2018": "'",  # left single quote
        "\u2019": "'",  # right single quote
        "\u201c": '"',  # left double quote
        "\u201d": '"',  # right double quote
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u2012": "-",  # figure dash
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
    }
)

_WHITESPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Return a canonical form of text for comparison."""
    # Concept: NFKC (Unicode compatibility normalization). It rewrites "compatibility"
    # characters into their plain letters. For example the single character "ﬁ" (U+FB01)
    # becomes the two letters "fi". So a quote typed with "fi" matches a PDF that stores
    # the ligature. Do this first, because later steps expect plain characters.
    text = unicodedata.normalize("NFKC", text)
    # Lowercasing makes "Retrieval" and "retrieval" equal. Done before the hyphen rule,
    # so the lowercase lookahead sees the same letters on both sides.
    text = text.lower()
    text = text.translate(_PUNCT_MAP)
    # The hyphen rule must run before whitespace is collapsed, because it looks for
    # the newline itself.
    text = _LINE_BREAK_HYPHEN.sub("", text)
    # Concept: whitespace collapse. Text from a PDF has newlines, tabs and runs of
    # spaces where a person would type one space. Replacing each run with a single
    # space makes "a\n  b" and "a b" equal. strip() removes leading and trailing space.
    return _WHITESPACE.sub(" ", text).strip()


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


def _contains(page_text: str, normalized_quote: str) -> bool:
    """Substring test on one text, tolerating hyphenation differences."""
    if normalized_quote in page_text:
        return True
    # Concept: a fallback comparison. A line-broken "retrieval-" + "augmented" is stored
    # on the page as "retrievalaugmented", while a person (or an agent) copying the quote
    # naturally writes "retrieval-augmented". Dropping every hyphen on both sides makes
    # those equal. It is slightly more lenient, which is acceptable here: the quote is
    # already at least 20 characters, so a hyphen-free match is still specific evidence.
    return normalized_quote.replace("-", "") in page_text.replace("-", "")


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
