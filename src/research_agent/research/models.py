"""The shared vocabulary of the research harness: sessions, sources, findings, questions.

What: small pydantic types plus the size limits and the token estimate every other module in
this package uses. Why: the ledger, the verifier, the brief builder and the MCP tools are written
separately, and they only fit together if they agree on these shapes and numbers. Keeping them
in one file with no logic of their own is what lets them be built in parallel. How it fits:
ledger.py stores these types in SQLite, verify.py fills in `verified` and `failures`, brief.py
renders them under a token budget, tools.py exposes them over MCP.

Concept: the ledger is not a source of truth about the world. A `Finding` is Claude's CLAIM,
plus a quote. The harness's only guarantee is the `verified` flag: that the quote really
appears in a registered source. A claim whose quote does not verify is stored as unverified and
is never put in a report.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SourceKind = Literal["paper", "web"]
Stance = Literal["supported", "contested", "ruled_out"]

# Concept: size limits. Every string that crosses the tool boundary is capped, so one careless
# call cannot bloat the ledger or a later brief. Over-limit input is rejected, not truncated,
# because silently cutting a quote would make it fail verification for a confusing reason.
MAX_GOAL_CHARS = 1000
MAX_CLAIM_CHARS = 500
MAX_QUOTE_CHARS = 1500
MAX_QUESTION_CHARS = 300

# Concept: a token estimate with no tokenizer dependency. English text averages about four
# characters per token, so chars / 4 is close enough to size a budget. It is NOT a billing
# number and it excludes the model's own reasoning; the docs say so wherever it is reported.
CHARS_PER_TOKEN = 4
DEFAULT_BRIEF_TOKENS = 800

# Concept: failure codes are plain strings so they survive JSON and SQLite unchanged. A finding
# with an empty `failures` list and verified=True passed the gate.
FAIL_SOURCE_MISSING = "source_missing"
FAIL_QUOTE_TOO_SHORT = "quote_too_short"
FAIL_QUOTE_NOT_FOUND = "quote_not_found"
FAIL_PAGE_REQUIRED = "page_required"
FAIL_PAGE_OUT_OF_RANGE = "page_out_of_range"


def estimate_tokens(text: str) -> int:
    """Rough token count of a text: characters divided by four, rounded up."""
    return -(-len(text) // CHARS_PER_TOKEN)


class Session(BaseModel):
    """One research thread. `closed_at` is None while it is open. Times are ISO 8601 UTC."""

    id: str
    goal: str = Field(max_length=MAX_GOAL_CHARS)
    created_at: str
    closed_at: str | None = None


class Source(BaseModel):
    """Something a quote can be checked against.

    Paper ids look like "paper:2005.11401"; web ids look like "web:<first 12 hex of sha256>".
    A web source is a snapshot the SERVER fetched, stored under data/web/ and identified by the
    hash of its text, so the same page text always gets the same id.
    """

    id: str
    kind: SourceKind
    title: str
    url: str | None = None
    arxiv_id: str | None = None
    sha256: str | None = None
    # Path of the web snapshot relative to the data folder; None for papers.
    snapshot_path: str | None = None
    fetched_at: str


class Finding(BaseModel):
    """One claim plus its supporting quote. The gate sets `verified`, never the caller."""

    id: int | None = None
    session_id: str
    source_id: str
    claim: str = Field(max_length=MAX_CLAIM_CHARS)
    quote: str = Field(max_length=MAX_QUOTE_CHARS)
    # Page of the quote for a paper (1-based); None for a web source.
    page: int | None = None
    stance: Stance = "supported"
    verified: bool = False
    failures: list[str] = Field(default_factory=list)
    created_at: str


class OpenQuestion(BaseModel):
    """A sub-question still to answer. `resolution` says how it was closed."""

    id: int | None = None
    session_id: str
    text: str = Field(max_length=MAX_QUESTION_CHARS)
    resolved: bool = False
    resolution: str | None = None
    created_at: str


class UsageRow(BaseModel):
    """What one tool call returned, in characters, so a session's output size can be totalled."""

    session_id: str
    tool: str
    out_chars: int
    created_at: str
