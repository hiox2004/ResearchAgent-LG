"""Deciding which retrieved items count as correct.

What: turns a ranked list of retrieved items plus a question's expected passages into
a list of 0/1 flags, one per rank. Why: all three metrics (recall, MRR, nDCG) are
computed from those flags, so the hit rule lives in exactly one place. How it fits:
the runner calls relevance_flags() for each question and hands the flags to metrics.py.

Three levels of strictness:
- "paper": the right paper came back (any page).
- "page": the right paper AND the right page came back.
- "passage": the right paper, the right page, AND the retrieved text actually covers the
  gold quote. This is the level that tests whether a chunk contains the answer, and it
  only makes sense once real chunks exist (Phase 3 onward).

Targets: each expected passage is its own target unless it shares a `group` with others,
in which case the group is one target found by any of its members (gold-v2 alternatives,
see gold.answer_targets). Recall is the share of targets found.
"""

from typing import Literal

from research_agent.evals.gold import ExpectedPassage, answer_targets
from research_agent.evals.quote_check import normalize
from research_agent.evals.retriever import RetrievedItem

Level = Literal["paper", "page", "passage"]

# Concept: how much of the quote a chunk must contain to count. Chunks are cut at fixed
# sizes, so a quote near a cut may be split across two chunks. Requiring at least half of
# the quote in one chunk accepts the chunk that holds most of it and rejects a chunk that
# only brushes the edge.
PASSAGE_OVERLAP_THRESHOLD = 0.5

# Concept: n-gram overlap. Comparing runs of 4 consecutive words, instead of single words,
# means common words ("the", "of", "model") cannot create a match by accident.
_NGRAM = 4


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    n = min(n, max(len(words), 1))
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def quote_overlap(text: str, quote: str) -> float:
    """Share of the quote (0..1) that appears in `text`, by 4-word runs."""
    nq = normalize(quote)
    nt = normalize(text)
    if not nq or not nt:
        return 0.0
    # A verbatim hit is the common case and needs no n-grams.
    if nq in nt:
        return 1.0
    quote_grams = _ngrams(nq.split(), _NGRAM)
    if not quote_grams:
        return 0.0
    text_grams = _ngrams(nt.split(), _NGRAM)
    return len(quote_grams & text_grams) / len(quote_grams)


def _matches(item: RetrievedItem, passage: ExpectedPassage, level: Level) -> bool:
    if item.arxiv_id != passage.arxiv_id:
        return False
    if level == "paper":
        return True
    if item.page != passage.page:
        return False
    if level == "page":
        return True
    return quote_overlap(item.text, passage.quote) >= PASSAGE_OVERLAP_THRESHOLD


def _level_key(p: ExpectedPassage, level: Level) -> tuple:
    if level == "paper":
        return (p.arxiv_id,)
    if level == "page":
        return (p.arxiv_id, p.page)
    return (p.arxiv_id, p.page, normalize(p.quote))


def _distinct_targets(
    expected: list[ExpectedPassage], level: Level
) -> list[list[ExpectedPassage]]:
    # Concept: two expected passages on the same paper are one target at paper level, and
    # on the same page are one target at page level. Without this, a question whose two
    # quotes sit on one page could never reach recall 1.0 with a single chunk.
    # Each target is a list of alternatives (see gold.answer_targets); a target is keyed by
    # the set of its members' keys, so a repeated target is counted once.
    seen: set[frozenset] = set()
    targets: list[list[ExpectedPassage]] = []
    for alternatives in answer_targets(expected):
        key = frozenset(_level_key(p, level) for p in alternatives)
        if key not in seen:
            seen.add(key)
            targets.append(alternatives)
    return targets


def relevance_flags(
    items: list[RetrievedItem], expected: list[ExpectedPassage], level: Level
) -> tuple[list[int], int]:
    """Return (flags, n_relevant): flags[i] is 1 if rank i found a not-yet-found target.

    n_relevant is the number of distinct targets, the denominator for recall and the
    size of the ideal ranking for nDCG.
    """
    targets = _distinct_targets(expected, level)
    found = [False] * len(targets)
    flags: list[int] = []
    for item in items:
        hit = 0
        for i, target in enumerate(targets):
            # Concept: each target can be found only once. A retriever that returns five
            # chunks of the correct paper must not score five hits; otherwise returning
            # many chunks from one paper would inflate recall and nDCG.
            if not found[i] and any(_matches(item, p, level) for p in target):
                found[i] = True
                hit = 1
                break
        flags.append(hit)
    return flags, len(targets)
