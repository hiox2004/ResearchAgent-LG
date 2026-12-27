"""Shared quote matching: normalize text and test whether a quote is inside it.

What: `normalize` turns text into a canonical form (same words, spacing and case, no ligatures
or curly quotes). `contains` is the substring test that tolerates hyphenation differences.
`MIN_QUOTE_CHARS` is the shortest quote that counts as evidence. Why: two places need the same
fairness rule. The gold-set checker compares a quote to a PDF page, and the research ledger
compares a claimed quote to a paper page or to a snapshot of a web page. One shared rule means a
quote is judged the same way everywhere. How it fits: evals/quote_check.py re-exports these
names, so its callers are unchanged; research/verify.py imports them directly.
"""

import re
import unicodedata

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


def contains(page_text: str, normalized_quote: str) -> bool:
    """Substring test on one text, tolerating hyphenation differences."""
    if normalized_quote in page_text:
        return True
    # Concept: a fallback comparison. A line-broken "retrieval-" + "augmented" is stored
    # on the page as "retrievalaugmented", while a person (or an agent) copying the quote
    # naturally writes "retrieval-augmented". Likewise a PDF line break inside "Lucene-\nBM25"
    # becomes "lucenebm25" on the page, while the search hit shows "Lucene- BM25" (hyphen, then
    # a space). Dropping every hyphen AND every space on both sides makes those equal.
    # Tradeoff (found in review, after a real quote was wrongly rejected): this is more lenient
    # about word boundaries. It stays safe because the quote is already at least 20 characters
    # and every letter and digit must still match in order, so a changed number or a dropped
    # "not" still fails (tests/test_quote_check.py).
    return _squash(normalized_quote) in _squash(page_text)


def _squash(text: str) -> str:
    """Remove hyphens and all whitespace, keeping every letter and digit in order."""
    return _WHITESPACE.sub("", text.replace("-", ""))
