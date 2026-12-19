"""Deciding which retrieved items count as correct.

What: turns a ranked list of retrieved items plus a question's expected passages into
a list of 0/1 flags, one per rank. Why: all three metrics (recall, MRR, nDCG) are
computed from those flags, so the hit rule lives in exactly one place. How it fits:
the runner calls relevance_flags() for each question and hands the flags to metrics.py.

Two levels of strictness:
- "paper": the right paper came back (any page).
- "page": the right paper AND the right page came back.
Passage-level matching on quote overlap is added in Phase 3, when real chunks exist.
"""

from typing import Literal

from research_agent.evals.gold import ExpectedPassage
from research_agent.evals.retriever import RetrievedItem

Level = Literal["paper", "page"]


def _target_key(passage: ExpectedPassage | RetrievedItem, level: Level) -> tuple:
    # The thing two records must share to count as the same target.
    return (passage.arxiv_id,) if level == "paper" else (passage.arxiv_id, passage.page)


def relevance_flags(
    items: list[RetrievedItem], expected: list[ExpectedPassage], level: Level
) -> tuple[list[int], int]:
    """Return (flags, n_relevant): flags[i] is 1 if rank i found a not-yet-found target.

    n_relevant is the number of distinct targets, the denominator for recall and the
    size of the ideal ranking for nDCG.
    """
    targets = {_target_key(p, level) for p in expected}
    found: set[tuple] = set()
    flags: list[int] = []
    for item in items:
        key = _target_key(item, level)
        # Concept: each target can be found only once. A retriever that returns five
        # chunks of the correct paper must not score five hits; otherwise returning
        # many chunks from one paper would inflate recall and nDCG.
        if key in targets and key not in found:
            found.add(key)
            flags.append(1)
        else:
            flags.append(0)
    return flags, len(targets)
