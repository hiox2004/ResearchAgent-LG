"""The verification gate: does a finding's quote really appear in its registered source?

What: `verify_finding` takes one `Source`, a page number, a quote and the data folder, and
returns a `VerifyResult` saying whether the quote is really there, plus the failure codes if
not. `VerifyResult` is the small pydantic record that carries that answer. Why: the research
ledger stores what Claude CLAIMS. Only this gate can set `verified` to True, so a claim with a
made-up or misplaced quote never reaches a report. How it fits: models.py defines the failure
codes and `Source`; provenance/quote_match.py and evals/quote_check.py do the text matching;
papers are looked up in the frozen manifest first and then in the live manifest (see
live/feed.py); web sources are re-read from their stored snapshot on disk. tools.py calls
`verify_finding` before it stores a finding (the ledger itself only stores the result), and
brief.py only renders findings with `verified=True`.
"""

import hashlib
from collections.abc import Callable
from pathlib import Path

import pymupdf
from pydantic import BaseModel, Field

from research_agent.evals.quote_check import verify_quote
from research_agent.ingestion.pdf_text import MANIFEST_NAME
from research_agent.ingestion.seeds import SNAPSHOT_VERSION
from research_agent.live.feed import LIVE_SNAPSHOT_VERSION, live_dir, live_manifest_path
from research_agent.provenance.corpus_manifest import load_manifest
from research_agent.provenance.quote_match import MIN_QUOTE_CHARS, contains, normalize
from research_agent.research.models import (
    FAIL_PAGE_OUT_OF_RANGE,
    FAIL_PAGE_REQUIRED,
    FAIL_QUOTE_NOT_FOUND,
    FAIL_QUOTE_TOO_SHORT,
    FAIL_SOURCE_MISSING,
    Source,
)


# Concept: a result object instead of a bare bool. The caller needs to know WHY a finding
# failed (wrong page, missing file, altered snapshot) so it can tell Claude what to fix.
# `verified` is derived from `failures`, so the two can never disagree.
class VerifyResult(BaseModel):
    verified: bool
    failures: list[str] = Field(default_factory=list)


def _pdf_for(arxiv_id: str, data_dir: Path) -> Path | None:
    """Find the PDF of an arXiv id: frozen manifest first, then the live manifest.

    Returns None instead of raising, because a missing paper is an ordinary verification
    outcome (the gate reports it as FAIL_SOURCE_MISSING), not a programming error.
    """
    # Concept: search order. The frozen eval corpus is checked first, so an id that exists
    # in both is resolved to the fixed, audited copy. Each manifest has its own snapshot name,
    # and load_manifest refuses a mismatch, so the two cannot be mixed up.
    # Each entry is (manifest file, snapshot name, folder that its pdf_path is relative to).
    candidates = (
        (data_dir / MANIFEST_NAME, SNAPSHOT_VERSION, data_dir),
        (live_manifest_path(data_dir), LIVE_SNAPSHOT_VERSION, live_dir(data_dir)),
    )
    for manifest_path, snapshot, base in candidates:
        try:
            manifest = load_manifest(manifest_path, snapshot)
        except (OSError, ValueError):
            # Unreadable or wrong-snapshot manifest: treat it as having no answer here.
            continue
        matches = [e for e in manifest.entries.values() if e.arxiv_id == arxiv_id]
        if not matches:
            continue
        # Same rule as pdf_for_arxiv_id: quotes are checked against the newest edition.
        latest = max(matches, key=lambda e: e.arxiv_version)
        pdf = base / latest.pdf_path
        if pdf.is_file():
            return pdf
    return None


def make_quote_checker(data_dir: Path) -> Callable[[str, int, str], bool]:
    """Build the page check the search path uses to pick quotes the gate will accept.

    Concept: the same test as the gate (`verify_quote` on the paper's PDF page), wrapped as a
    plain function (arxiv_id, page, quote) -> bool. The PDF lookup is remembered per paper,
    because choosing one quote may test several candidates and reloading the manifests each
    time would be slow. A missing or unreadable PDF answers False, so the caller falls back to
    its unchecked pick and the gate reports the problem later instead of it being hidden.
    """
    pdfs: dict[str, Path | None] = {}

    def check(arxiv_id: str, page: int, quote: str) -> bool:
        if arxiv_id not in pdfs:
            pdfs[arxiv_id] = _pdf_for(arxiv_id, data_dir)
        pdf = pdfs[arxiv_id]
        if pdf is None:
            return False
        try:
            return verify_quote(pdf, page, quote)
        except (OSError, RuntimeError, ValueError):
            return False

    return check


def _check_paper(source: Source, page: int | None, quote: str, data_dir: Path) -> list[str]:
    """Failures for a paper quote. An empty list means the quote is on that page."""
    # Concept: a paper quote is only evidence about one page, so the page is required.
    # Without it we could not say where the quote was copied from.
    if page is None:
        return [FAIL_PAGE_REQUIRED]
    if source.arxiv_id is None:
        return [FAIL_SOURCE_MISSING]
    pdf = _pdf_for(source.arxiv_id, data_dir)
    if pdf is None:
        return [FAIL_SOURCE_MISSING]
    try:
        # Concept: a context manager closes the PDF even if reading the page count fails.
        with pymupdf.open(pdf) as doc:
            page_count = len(doc)
        if not 1 <= page <= page_count:
            return [FAIL_PAGE_OUT_OF_RANGE]
        # verify_quote does the real work: whitespace, case, ligatures and hyphens are all
        # tolerated there, and both reading orders of the page are searched.
        if not verify_quote(pdf, page, quote):
            return [FAIL_QUOTE_NOT_FOUND]
    except (OSError, RuntimeError, ValueError):
        # A PDF that exists but cannot be opened is treated as unusable evidence, not a crash.
        return [FAIL_SOURCE_MISSING]
    return []


def _check_web(source: Source, quote: str, data_dir: Path) -> list[str]:
    """Failures for a web quote, checked against the stored snapshot text.

    The page number is ignored for web sources: a web page has no pages, only text.
    A snapshot whose bytes no longer hash to `source.sha256` was altered after it was
    fetched, so it is reported as FAIL_SOURCE_MISSING: the evidence we registered is gone.
    """
    if source.snapshot_path is None:
        return [FAIL_SOURCE_MISSING]
    # Concept: path containment. The snapshot path comes from the database, so before
    # opening it we resolve it and confirm it stays inside the data folder. A path such as
    # "../../secret" is refused instead of read.
    base = data_dir.resolve()
    path = (data_dir / source.snapshot_path).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        return [FAIL_SOURCE_MISSING]
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return [FAIL_SOURCE_MISSING]
    # Concept: the fingerprint. The web id is a hash of the text, so re-hashing the text we
    # just read proves it is still the page we registered. A mismatch means someone edited
    # the snapshot file, and the quote can no longer be trusted to come from that page.
    if source.sha256 is None or hashlib.sha256(text.encode("utf-8")).hexdigest() != source.sha256:
        return [FAIL_SOURCE_MISSING]
    # Concept: the same tolerant matcher as papers, so a curly quote or a ligature in the
    # snapshot still matches a plain-typed quote.
    if not contains(normalize(text), normalize(quote)):
        return [FAIL_QUOTE_NOT_FOUND]
    return []


def verify_finding(source: Source, page: int | None, quote: str, data_dir: Path) -> VerifyResult:
    """Decide whether a quote is really in its source. Never raises for bad input.

    Every problem is returned as a failure code, so the caller can store the finding as
    unverified with the reason attached.
    """
    # Concept: a quote that is too short is rejected for every kind of source before any file
    # is opened. A two-word quote matches almost anywhere, so it proves nothing.
    if len(normalize(quote)) < MIN_QUOTE_CHARS:
        failures = [FAIL_QUOTE_TOO_SHORT]
    elif source.kind == "paper":
        failures = _check_paper(source, page, quote, data_dir)
    elif source.kind == "web":
        failures = _check_web(source, quote, data_dir)
    else:
        failures = [FAIL_SOURCE_MISSING]
    # Concept: verified is computed from failures, never set by hand, so "verified with
    # failures" cannot happen.
    return VerifyResult(verified=not failures, failures=failures)
