"""Shared data shapes for the research agent.

What: the pydantic models that every module agrees on. Right now that is `Paper`,
one arXiv paper's metadata. Why: if each module invented its own dict layout,
a renamed field would break things silently in faraway code. One model, defined
once, makes a mismatch fail loudly at the boundary where bad data enters. How it
fits: the arXiv client builds `Paper` objects, the downloader and the corpus
manifest consume them, and later phases add `Chunk` and `Evidence` here.
"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict


# Concept: pydantic BaseModel. Declaring typed fields gives you validation for
# free: Paper(published="not a date") raises a clear error instead of storing
# garbage. frozen=True makes instances immutable, so a Paper cannot be changed by
# accident after it is built. That matters because it is used as a record of what
# arXiv told us at fetch time.
class Paper(BaseModel):
    model_config = ConfigDict(frozen=True)

    # Concept: identity = (arxiv_id, arxiv_version). "2005.11401" names the paper;
    # the version says which edition of it. A new version can change the text, so
    # it must count as a different record (see Doc/decisions/001-frozen-vs-live-corpus.md).
    arxiv_id: str  # without the version suffix, e.g. "2005.11401"
    arxiv_version: int  # 1, 2, 3, ...

    title: str
    authors: list[str]
    abstract: str

    # published = date of version 1. updated = date of the latest version. We keep
    # both: published tells a reader how old the ideas are, updated tells us if the
    # PDF may have changed. Both are timezone-aware UTC datetimes.
    published: datetime
    updated: datetime

    primary_category: str  # e.g. "cs.CL"
    categories: list[str]
    pdf_url: str

    # Concept: source type. Today every record is an arXiv "paper". Later phases add
    # docs, release notes, issues and blogs, which carry different weight as evidence
    # (see Doc/PLAN.md, Positioning). Adding the field now, with a default, means old
    # records stay valid and the later phases need no migration.
    source_type: str = "paper"

    @property
    def key(self) -> str:
        """Unique, filename-safe id for this exact edition, e.g. '2005.11401v4'."""
        # Used as the PDF filename and as the manifest key. Putting the version in
        # the name means two editions of one paper can never overwrite each other.
        return f"{self.arxiv_id}v{self.arxiv_version}"
