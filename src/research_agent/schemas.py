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


# Concept: Block. The parser's output unit: one paragraph-sized piece of PDF text with
# the facts the chunker needs (which page, how big the font was, whether it is a heading).
# Keeping this separate from Chunk means parsing and chunking can be improved and tested
# independently, and a bad parse can be inspected before any chunk is made.
class Block(BaseModel):
    model_config = ConfigDict(frozen=True)

    page: int  # 1-based, as printed by a PDF viewer
    text: str
    font_size: float  # dominant font size of the block, in points
    is_heading: bool


# Concept: Chunk. The unit of retrieval and of citation. Every field below exists so that
# any answer can be traced back to an exact PDF page and the exact code that produced it
# (see Doc/PLAN.md section 4.2). A chunk never spans two pages, so its page is exact.
class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str  # f"{doc_id}:{chunk_index}", unique across the corpus
    doc_id: str  # Paper.key, e.g. "2005.11401v4"
    arxiv_id: str
    arxiv_version: int
    chunk_index: int  # position within the document, 0-based
    page: int  # 1-based
    section: str  # nearest heading above this text, or "Front matter"
    text: str
    content_hash: str  # sha256 of text: detects change and dedupes
    pdf_sha256: str  # the PDF the text came from (links to the corpus manifest)
    parser_version: str
    chunker_version: str
    source_type: str = "paper"


# --- Phase 7: grounding -------------------------------------------------------------------
# Concept: an Evidence record is a CLAIM about where text came from. It carries enough to be
# re-checked without trusting whoever produced it: the chunk id, the exact quote, and the
# hashes that tie the quote to a specific chunk text and a specific PDF file.
class Evidence(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    arxiv_id: str
    arxiv_version: int
    page: int
    section: str = ""
    quote: str  # a span copied from the chunk text; must be verifiable verbatim
    chunk_content_hash: str  # sha256 of the chunk text the quote came from
    pdf_sha256: str  # the PDF the chunk came from (links to the corpus manifest)
    source_type: str = "paper"
    url: str = ""  # e.g. the arXiv abs URL, for humans
    published: str = ""  # ISO date of version 1, so readers can judge how current it is


class EvidencePack(BaseModel):
    """What the loop hands to a future answer step: the question plus checkable evidence."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    question: str
    evidence: list[Evidence]
