"""Tests for research_agent.research.verify: the gate that decides if a finding is evidence.

What this checks: a paper quote passes only on the page it is really on; wrong pages, bad
page numbers, unknown papers, missing page numbers and too-short quotes all fail with the
right code; a web quote passes against its stored snapshot, fails when absent, and the gate
notices when the snapshot file was altered; live-corpus papers are found through the live
manifest.
Why it matters: `verified` is the only guarantee the research harness makes. If this gate
accepted a quote that is not in the source, a wrong claim would reach a report.
How: every PDF and manifest is written inside tmp_path, so no test reads the real corpus,
the network or the real data folder.
"""

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pymupdf

from research_agent.ingestion.pdf_text import MANIFEST_NAME
from research_agent.ingestion.seeds import SNAPSHOT_VERSION
from research_agent.live.feed import LIVE_SNAPSHOT_VERSION, live_manifest_path
from research_agent.provenance.corpus_manifest import ManifestEntry, load_manifest, save_manifest
from research_agent.research.models import (
    FAIL_PAGE_OUT_OF_RANGE,
    FAIL_PAGE_REQUIRED,
    FAIL_QUOTE_NOT_FOUND,
    FAIL_QUOTE_TOO_SHORT,
    FAIL_SOURCE_MISSING,
    Source,
)
from research_agent.research.verify import VerifyResult, verify_finding

RAG_QUOTE = "Retrieval-augmented generation combines a retriever with a generator."
NOW = "2026-01-01T00:00:00Z"


def _make_pdf(path: Path, pages: list[list[str]]) -> Path:
    """Write a PDF with one page per list; each string is one line on that page."""
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        for i, text in enumerate(lines):
            # Concept: insert_text places one line at a point, measured from the top-left
            # corner in points. Spacing lines 18 points apart keeps them separate.
            page.insert_text((72, 72 + 18 * i), text)
    doc.save(path)
    doc.close()
    return path


def _register_paper(data_dir: Path, arxiv_id: str, pages: list[list[str]], *, live: bool) -> Path:
    """Write a PDF and record it in the frozen or the live manifest, using the real API."""
    # Concept: the live corpus keeps its PDFs and manifest in their own folder, and its
    # manifest stores pdf_path relative to that folder (see live/feed.py).
    if live:
        pdf_dir = data_dir / "live" / "pdfs"
        manifest_path = live_manifest_path(data_dir)
        snapshot, relative = LIVE_SNAPSHOT_VERSION, f"pdfs/{arxiv_id}v1.pdf"
    else:
        pdf_dir = data_dir / "pdfs"
        manifest_path = data_dir / MANIFEST_NAME
        snapshot, relative = SNAPSHOT_VERSION, f"pdfs/{arxiv_id}v1.pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pdf = _make_pdf(pdf_dir / f"{arxiv_id}v1.pdf", pages)
    manifest = load_manifest(manifest_path, snapshot)
    manifest.add(
        ManifestEntry(
            arxiv_id=arxiv_id,
            arxiv_version=1,
            published=datetime(2020, 5, 22, tzinfo=UTC),
            pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
            pdf_path=relative,
            fetched_at=datetime(2026, 1, 1, tzinfo=UTC),
            query="test",
        )
    )
    save_manifest(manifest, manifest_path)
    return pdf


def _paper_source(arxiv_id: str) -> Source:
    return Source(
        id=f"paper:{arxiv_id}",
        kind="paper",
        title="A test paper",
        arxiv_id=arxiv_id,
        fetched_at=NOW,
    )


def _register_paper_fixture(data_dir: Path) -> Path:
    """A frozen paper whose quote is on page 2 only. Returns the PDF path."""
    return _register_paper(
        data_dir,
        "2005.11401",
        [["Introduction to the method"], [RAG_QUOTE]],
        live=False,
    )


def _web_source(data_dir: Path, text: str, name: str = "snap.txt") -> Source:
    """Write a web snapshot the way the server would and return the Source that points at it."""
    # Concept: the web id is a hash of the text, so the source's sha256 is the hash of exactly
    # the bytes stored in the snapshot file. Tampering with the file breaks this equality.
    snapshot = data_dir / "web" / name
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_text(text, encoding="utf-8")
    return Source(
        id="web:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12],
        kind="web",
        title="A test page",
        url="https://example.com/page",
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        snapshot_path=f"web/{name}",
        fetched_at=NOW,
    )


def test_valid_paper_quote_on_right_page_verifies(tmp_path: Path) -> None:
    _register_paper_fixture(tmp_path)
    result = verify_finding(_paper_source("2005.11401"), 2, RAG_QUOTE, tmp_path)
    assert result == VerifyResult(verified=True, failures=[])


def test_same_quote_on_wrong_page_fails(tmp_path: Path) -> None:
    _register_paper_fixture(tmp_path)
    result = verify_finding(_paper_source("2005.11401"), 1, RAG_QUOTE, tmp_path)
    assert result.verified is False
    assert result.failures == [FAIL_QUOTE_NOT_FOUND]


def test_quote_not_in_paper_fails(tmp_path: Path) -> None:
    _register_paper_fixture(tmp_path)
    invented = "Transformers were invented by a team working at a research lab in 1999."
    result = verify_finding(_paper_source("2005.11401"), 2, invented, tmp_path)
    assert result.verified is False
    assert result.failures == [FAIL_QUOTE_NOT_FOUND]


def test_page_zero_and_too_large_are_out_of_range(tmp_path: Path) -> None:
    _register_paper_fixture(tmp_path)
    source = _paper_source("2005.11401")
    assert verify_finding(source, 0, RAG_QUOTE, tmp_path).failures == [FAIL_PAGE_OUT_OF_RANGE]
    assert verify_finding(source, 5, RAG_QUOTE, tmp_path).failures == [FAIL_PAGE_OUT_OF_RANGE]


def test_paper_without_page_requires_one(tmp_path: Path) -> None:
    _register_paper_fixture(tmp_path)
    result = verify_finding(_paper_source("2005.11401"), None, RAG_QUOTE, tmp_path)
    assert result.verified is False
    assert result.failures == [FAIL_PAGE_REQUIRED]


def test_unknown_arxiv_id_is_source_missing(tmp_path: Path) -> None:
    _register_paper_fixture(tmp_path)
    result = verify_finding(_paper_source("9999.99999"), 2, RAG_QUOTE, tmp_path)
    assert result.failures == [FAIL_SOURCE_MISSING]


def test_short_quote_is_rejected_for_any_source(tmp_path: Path) -> None:
    _register_paper_fixture(tmp_path)
    paper = verify_finding(_paper_source("2005.11401"), 2, "The model", tmp_path)
    assert paper.verified is False
    assert paper.failures == [FAIL_QUOTE_TOO_SHORT]

    web = verify_finding(
        _web_source(tmp_path, "The model is trained."), None, "The model", tmp_path
    )
    assert web.failures == [FAIL_QUOTE_TOO_SHORT]


def test_web_snapshot_hit_verifies(tmp_path: Path) -> None:
    text = "Our results show that dense retrieval beats the sparse baseline on every task."
    source = _web_source(tmp_path, text)
    result = verify_finding(source, None, "dense retrieval beats the sparse baseline", tmp_path)
    assert result == VerifyResult(verified=True, failures=[])


def test_web_snapshot_miss_fails(tmp_path: Path) -> None:
    text = "Our results show that dense retrieval beats the sparse baseline on every task."
    source = _web_source(tmp_path, text)
    result = verify_finding(
        source, None, "sparse retrieval beats the dense model everywhere", tmp_path
    )
    assert result.verified is False
    assert result.failures == [FAIL_QUOTE_NOT_FOUND]


def test_web_page_number_is_ignored(tmp_path: Path) -> None:
    text = "Our results show that dense retrieval beats the sparse baseline on every task."
    source = _web_source(tmp_path, text)
    result = verify_finding(source, 7, "dense retrieval beats the sparse baseline", tmp_path)
    assert result.verified is True


def test_tampered_web_snapshot_is_source_missing(tmp_path: Path) -> None:
    original = "Our results show that dense retrieval beats the sparse baseline on every task."
    source = _web_source(tmp_path, original)
    # Someone edits the stored snapshot after it was fetched. The quote is still in the file,
    # but the file no longer hashes to what the source registered, so it is not evidence.
    (tmp_path / "web" / "snap.txt").write_text(
        "Our results show that dense retrieval beats the sparse baseline on every task. EDITED",
        encoding="utf-8",
    )
    result = verify_finding(source, None, "dense retrieval beats the sparse baseline", tmp_path)
    assert result.verified is False
    assert result.failures == [FAIL_SOURCE_MISSING]


def test_web_snapshot_path_outside_data_folder_is_refused(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("dense retrieval beats the sparse baseline on every task", encoding="utf-8")
    source = Source(
        id="web:000000000000",
        kind="web",
        title="escape attempt",
        sha256=hashlib.sha256(outside.read_bytes()).hexdigest(),
        snapshot_path="../outside.txt",
        fetched_at=NOW,
    )
    result = verify_finding(source, None, "dense retrieval beats the sparse baseline", data_dir)
    assert result.failures == [FAIL_SOURCE_MISSING]


def test_web_quote_tolerates_ligatures_and_curly_quotes(tmp_path: Path) -> None:
    # The snapshot stores the "ﬁ" ligature and curly quotes, as text copied from a web page
    # often does. The quote is typed with plain letters and straight quotes.
    text = "The ﬁnal ruling said “dense retrieval” wins on every benchmark we ran."
    source = _web_source(tmp_path, text)
    quote = 'The final ruling said "dense retrieval" wins on every benchmark we ran.'
    assert verify_finding(source, None, quote, tmp_path).verified is True


def test_live_manifest_paper_verifies(tmp_path: Path) -> None:
    _register_paper(tmp_path, "2601.00001", [["Live paper opening page"], [RAG_QUOTE]], live=True)
    source = _paper_source("2601.00001")
    assert verify_finding(source, 2, RAG_QUOTE, tmp_path).verified is True
    assert verify_finding(source, 1, RAG_QUOTE, tmp_path).failures == [FAIL_QUOTE_NOT_FOUND]


def test_paper_with_missing_pdf_file_is_source_missing(tmp_path: Path) -> None:
    _register_paper_fixture(tmp_path).unlink()
    result = verify_finding(_paper_source("2005.11401"), 2, RAG_QUOTE, tmp_path)
    assert result.failures == [FAIL_SOURCE_MISSING]


def test_make_quote_checker_accepts_a_real_quote_and_rejects_others(tmp_path: Path) -> None:
    from research_agent.research.verify import make_quote_checker

    _register_paper(
        tmp_path,
        "2005.11401",
        [["Retrieval augmented generation mixes search with a language model."]],
        live=False,
    )
    check = make_quote_checker(tmp_path)
    assert check("2005.11401", 1, "mixes search with a language model")
    assert not check("2005.11401", 1, "this sentence is nowhere on the page at all")
    assert not check("2005.11401", 2, "mixes search with a language model")  # wrong page
    assert not check("9999.99999", 1, "mixes search with a language model")  # unknown paper
