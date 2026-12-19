"""Tests for research_agent.ingestion.downloader.

What this checks: a PDF is saved under its versioned name with the right fingerprint,
non-PDF and error responses are rejected without leaving files behind, and the
up-to-date check tells a matching file from a stale or missing one.
Why it matters: the downloader writes the corpus. A half-saved or HTML-as-PDF file
would silently poison every later step, so each failure path is tested.
How: httpx.MockTransport replaces the network with a fake handler, so these tests
never touch arXiv. tmp_path gives each test its own empty folder.
"""

from datetime import UTC, datetime

import httpx
import pytest

from research_agent.ingestion.downloader import (
    download_pdf,
    is_up_to_date,
    sha256_file,
)
from research_agent.schemas import Paper

# A few bytes that start like a real PDF. The content after the header does not matter
# for these tests, only the "%PDF" prefix and the exact bytes (for the hash check).
PDF_BYTES = b"%PDF-1.4\n% fake body for tests\n%%EOF\n"


def make_paper(version: int = 4) -> Paper:
    # Build a Paper directly, with no arXiv call. Only the fields the downloader reads
    # (key and pdf_url) matter here, but all required fields must still be filled in.
    now = datetime(2020, 5, 22, tzinfo=UTC)
    return Paper(
        arxiv_id="2005.11401",
        arxiv_version=version,
        title="Retrieval-Augmented Generation",
        authors=["Patrick Lewis"],
        abstract="An example abstract.",
        published=now,
        updated=now,
        primary_category="cs.CL",
        categories=["cs.CL"],
        pdf_url=f"https://arxiv.org/pdf/2005.11401v{version}",
    )


def client_returning(body: bytes, status: int = 200) -> httpx.Client:
    # MockTransport takes a handler function: it receives each outgoing request and
    # returns a canned response. This is how we test without a real network.
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=body)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_happy_path_writes_named_pdf_and_returns_sha256(tmp_path):
    paper = make_paper(version=4)
    client = client_returning(PDF_BYTES)

    path, sha = download_pdf(paper, tmp_path, client)

    # The file is named from paper.key, so the version is part of the name.
    assert path == tmp_path / "2005.11401v4.pdf"
    assert path.read_bytes() == PDF_BYTES
    # The returned hash must match the hash of the bytes actually on disk.
    assert sha == sha256_file(path)
    # The atomic write must leave no temporary .part file behind.
    assert not list(tmp_path.glob("*.part"))


def test_non_pdf_body_with_200_raises_and_leaves_no_files(tmp_path):
    # arXiv can return an HTML error page with status 200. That passes
    # raise_for_status, so only the "%PDF" check stops it.
    client = client_returning(b"<html>Service unavailable</html>", status=200)

    with pytest.raises(ValueError):
        download_pdf(make_paper(), tmp_path, client)

    # Nothing named *.pdf or *.part should exist: a rejected response writes nothing.
    assert list(tmp_path.iterdir()) == []


def test_http_404_raises_status_error_and_leaves_no_files(tmp_path):
    client = client_returning(b"not found", status=404)

    with pytest.raises(httpx.HTTPStatusError):
        download_pdf(make_paper(), tmp_path, client)

    assert list(tmp_path.iterdir()) == []


def test_is_up_to_date_true_when_hash_matches(tmp_path):
    path, sha = download_pdf(make_paper(), tmp_path, client_returning(PDF_BYTES))

    # Same file, same recorded hash: nothing needs downloading again.
    assert is_up_to_date(path, sha) is True


def test_is_up_to_date_false_on_wrong_hash(tmp_path):
    path, _ = download_pdf(make_paper(), tmp_path, client_returning(PDF_BYTES))

    # A recorded hash that does not match means the file is stale or was changed.
    assert is_up_to_date(path, "0" * 64) is False


def test_is_up_to_date_false_when_file_missing(tmp_path):
    missing = tmp_path / "2005.11401v4.pdf"

    # A file that is not on disk can never be up to date.
    assert is_up_to_date(missing, "0" * 64) is False


def test_two_versions_of_one_paper_produce_two_files(tmp_path):
    # Two editions of the same arXiv paper must never overwrite each other.
    v1_body = b"%PDF-1.4 version one"
    v2_body = b"%PDF-1.4 version two"

    path_v1, _ = download_pdf(make_paper(version=1), tmp_path, client_returning(v1_body))
    path_v2, _ = download_pdf(make_paper(version=2), tmp_path, client_returning(v2_body))

    assert path_v1 != path_v2
    assert path_v1.read_bytes() == v1_body
    assert path_v2.read_bytes() == v2_body
    assert {p.name for p in tmp_path.iterdir()} == {"2005.11401v1.pdf", "2005.11401v2.pdf"}
