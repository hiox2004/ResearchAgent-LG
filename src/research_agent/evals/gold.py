"""The gold set: hand-checkable questions with the exact passage that answers each.

What: pydantic models for one gold question, the passage that answers it, and the
whole versioned set, plus a loader. Why: an eval is only as trustworthy as its
answer key. Each answer is stored as (paper, page, quote), not as a chunk id.
Chunks do not exist yet and Phase 3 will change how they are cut, so a chunk-based
key would break every time the chunker changed. A page and a quote survive any
chunking strategy. How it fits: the runner reads a GoldSet, matching.py compares
retrieved items to each ExpectedPassage, and the quote checker proves each quote
really appears on its page of the PDF.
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


class GoldQuestion(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str  # e.g. "q017"
    question: str
    qtype: QuestionType
    # A comparison question lists passages from two or more papers. The list must not
    # be empty: a question with no answer cannot be scored.
    expected: list[ExpectedPassage] = Field(min_length=1)


class GoldSet(BaseModel):
    # Concept: the set is versioned and states how it was reviewed. Run manifests copy
    # these fields, so every score names the exact question set and how much to trust it.
    version: str  # e.g. "gold-v1"
    snapshot_version: str  # the frozen corpus it was written against
    review_status: str
    questions: list[GoldQuestion]


def load_gold(path: Path) -> GoldSet:
    """Read a gold set from a JSON file. Invalid files raise a clear pydantic error."""
    return GoldSet.model_validate(json.loads(path.read_text(encoding="utf-8")))
