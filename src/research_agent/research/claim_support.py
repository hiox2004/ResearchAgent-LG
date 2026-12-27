"""A cheap, offline warning for claims that a quote probably does not back.

What: `check_support(claim, quote)` compares the words and the numbers of a claim with the quote
that is recorded next to it, and returns a `SupportCheck` with a `supported_hint` flag, the
word `overlap`, the `missing_numbers` and the `reasons`. Why: the verification gate (verify.py)
only proves that the quote is really on the source page. It does not prove that the quote supports
the sentence the model wrote next to it. This module is a heuristic that flags likely mismatches.
It never changes `verified`; it only adds a hint for the worker to read. How it fits: tools.py
calls it inside `record_finding` and returns the result under a `support` key. The number
rule reuses `normalize` from provenance/quote_match.py, so text is compared the same way as in the
gate.

Concept: a heuristic is honest only when it says what it cannot do. A changed number is a strong
signal (a claim saying 85.9% next to a quote saying 81.2% is almost always wrong). Low word
overlap is a weak signal (paraphrase lowers it), so the thresholds below are untuned guesses.
"""

import re

from pydantic import BaseModel, Field

from research_agent.provenance.quote_match import normalize

# Concept: guessed thresholds, adjusted ONCE after the first measurement on 59 findings from the
# first experiment (scripts/measure_claim_support.py). That means the flag rate is not an
# out-of-sample accuracy: there are no human labels, so precision and recall are unknown.
# 0.35 flagged paraphrases that really are supported (a claim often adds a few words the quote
# lacks), so it was lowered to 0.2.
MIN_OVERLAP = 0.2

# Concept: a number is a digit run with an optional decimal part, or a thousands-separated
# number such as 1,000. Percent signs and hyphens are not matched, so "85.9%" gives "85.9"
# and "9%-19%" gives "9" and "19".
# A digit run that is part of a NAME is not a measured value: "GPT-4", "BGE M3", "ColBERTv2" carry
# a digit after a letter (or letter and hyphen), so those are skipped by the two lookbehinds.
_NUMBER = re.compile(r"(?<![a-z\d.,])(?<![a-z]-)(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)")
# Concept: a bare four-digit year (1900 to 2099) is usually a citation year, not a result.
_YEAR = re.compile(r"(?:19|20)\d{2}")
_WORD = re.compile(r"[a-z0-9]+")

# Concept: a small stopword list. Words that every sentence has (the, of, is) would make any
# two texts look alike, so they are not counted.
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)

# Concept: light stemming. Strip one common ending so "retrieves" and "retrieve" match.
# The stem must keep at least three letters, so "is" or "gas" are left alone.
_SUFFIXES = ("ing", "ed", "es", "s")


class SupportCheck(BaseModel):
    """The result of the offline support check. It is a hint, never a verdict."""

    supported_hint: bool
    overlap: float
    missing_numbers: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


def _stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _content_stems(text: str) -> set[str]:
    # Concept: normalize first, so case, curly quotes and ligatures do not change the words.
    words = _WORD.findall(normalize(text))
    return {_stem(w) for w in words if w not in _STOPWORDS}


def _numbers(text: str) -> list[str]:
    # Concept: numbers are compared as digit strings. The thousands commas are removed, so
    # "1,000" and "1000" are the same number.
    numbers = [m.replace(",", "") for m in _NUMBER.findall(normalize(text))]
    return [n for n in numbers if not _YEAR.fullmatch(n)]


def check_support(claim: str, quote: str) -> SupportCheck:
    """Return a hint on whether `quote` plausibly backs `claim`. Pure and deterministic."""
    if not claim.strip():
        return SupportCheck(supported_hint=False, overlap=0.0, reasons=["claim is empty"])

    claim_words = _content_stems(claim)
    if claim_words:
        shared = claim_words & _content_stems(quote)
        raw_overlap = len(shared) / len(claim_words)
    else:
        # Concept: a claim made only of stopwords has nothing to compare, so it cannot be
        # supported by this check. It is flagged rather than passed.
        raw_overlap = 0.0

    # Concept: every number the claim states must appear in the quote. Duplicates are removed
    # but the order of first appearance is kept, so the output is stable.
    quote_numbers = set(_numbers(quote))
    missing: list[str] = []
    for number in _numbers(claim):
        if number not in quote_numbers and number not in missing:
            missing.append(number)

    reasons: list[str] = []
    if missing:
        reasons.append(f"numbers not in quote: {', '.join(missing)}")
    if raw_overlap < MIN_OVERLAP:
        reasons.append(f"only {raw_overlap:.2f} of claim words appear in quote")

    # Concept: the hint is False when either signal fires. A False hint asks the worker to look
    # again, and it never changes the verified flag.
    hint = not missing and raw_overlap >= MIN_OVERLAP
    return SupportCheck(
        supported_hint=hint,
        overlap=round(raw_overlap, 3),
        missing_numbers=missing,
        reasons=reasons,
    )
