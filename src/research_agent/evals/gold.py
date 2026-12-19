"""The gold set: hand-checkable questions with the exact passage that answers each.

What: pydantic models for one gold question, the passage that answers it, and the
whole versioned set, plus a loader. Why: an eval is only as trustworthy as its
answer key. Each answer is stored as (paper, page, quote), not as a chunk id.
Chunks do not exist yet and Phase 3 will change how they are cut, so a chunk-based
key would break every time the chunker changed. A page and a quote survive any
chunking strategy. How it fits: the runner reads a GoldSet, matching.py compares
retrieved items to each answer target, and the quote checker proves each quote
really appears on its page of the PDF.

Added in gold-v2 (all optional, so gold-v1 files still load unchanged):
- ExpectedPassage.group: passages that share a group are ALTERNATIVES (any one of them
  answers the question). Passages without a group are each required (a comparison
  question needs every paper it compares). See `answer_targets`.
- GoldQuestion.split: "dev" or "test", the held-out split (see evals/gold/README.md).
- GoldQuestion.names_source: whether the question names its paper or method.
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Concept: question types. Reporting metrics per type shows where a retriever is weak
# (for example good at lookups, bad at comparisons).
QuestionType = Literal["single-fact", "numeric", "definition", "comparison", "limitation"]


class ExpectedPassage(BaseModel):
    model_config = ConfigDict(frozen=True)

    arxiv_id: str  # without version, e.g. "2005.11401"
    page: int  # 1-based, as printed by a PDF viewer
    # Text copied from that page. A script checks it really appears there, so a
    # hallucinated quote cannot enter the set.
    quote: str
    # Concept: any-of groups. The same fact is often stated twice in one paper (abstract
    # and results) or in two papers. If only one of those pages were the "right" answer, a
    # retriever that found the other would be scored as wrong. Passages with the same
    # non-empty group form ONE target that is found when any member is found. An empty
    # group (the default, and every gold-v1 passage) means "this passage is its own target".
    group: str = ""


class GoldQuestion(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str  # e.g. "q017"
    question: str
    qtype: QuestionType
    # A comparison question lists passages from two or more papers. The list must not
    # be empty: a question with no answer cannot be scored.
    expected: list[ExpectedPassage] = Field(min_length=1)
    # Concept: a held-out split. "dev" questions may be looked at while tuning; "test"
    # questions are only scored for final claims. "" means unassigned (gold-v1).
    split: str = ""
    # True if the question names the paper or its method (easier for keyword search);
    # None when nobody recorded it (gold-v1). Lets reports separate the two kinds.
    names_source: bool | None = None


class GoldSet(BaseModel):
    # Concept: the set is versioned and states how it was reviewed. Run manifests copy
    # these fields, so every score names the exact question set and how much to trust it.
    version: str  # e.g. "gold-v1"
    snapshot_version: str  # the frozen corpus it was written against
    review_status: str
    questions: list[GoldQuestion]


def answer_targets(expected: list[ExpectedPassage]) -> list[list[ExpectedPassage]]:
    """Group expected passages into targets: each target is a list of alternatives.

    An ungrouped passage is a target of its own; passages sharing a group are one target.
    Order follows the first appearance of each target, so results are deterministic.
    """
    targets: list[list[ExpectedPassage]] = []
    by_group: dict[str, list[ExpectedPassage]] = {}
    for passage in expected:
        if not passage.group:
            targets.append([passage])
        elif passage.group in by_group:
            by_group[passage.group].append(passage)
        else:
            # The list object is shared, so later members of the group land in this target.
            by_group[passage.group] = [passage]
            targets.append(by_group[passage.group])
    return targets


SPLITS = ("dev", "test")


def select_split(gold: GoldSet, split: str) -> GoldSet:
    """Return a copy of the set with only the questions of one split ("all" keeps every one).

    Concept: filtering a copy, not the file. The version string gets the split appended
    (for example "gold-v2:test") so a run manifest cannot be mistaken for a full-set run.
    """
    if split == "all":
        return gold
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS} or 'all'")
    kept = [q for q in gold.questions if q.split == split]
    if not kept:
        raise ValueError(f"gold set {gold.version!r} has no questions in split {split!r}")
    return gold.model_copy(update={"questions": kept, "version": f"{gold.version}:{split}"})


def load_gold(path: Path) -> GoldSet:
    """Read a gold set from a JSON file. Invalid files raise a clear pydantic error."""
    return GoldSet.model_validate(json.loads(path.read_text(encoding="utf-8")))
