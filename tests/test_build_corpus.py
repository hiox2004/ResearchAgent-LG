"""Tests for build_corpus: the idempotency rule is the main thing being checked."""

from datetime import UTC, datetime

import httpx
import pytest

from research_agent.ingestion import build_corpus as bc
from research_agent.ingestion.build_corpus import build_corpus
from research_agent.provenance.corpus_manifest import load_manifest
from research_agent.schemas import Paper


def make_paper(arxiv_id: str, version: int = 1) -> Paper:
    return Paper(
        arxiv_id=arxiv_id,
        arxiv_version=version,
        title=f"Paper {arxiv_id}",
        authors=["A. Author"],
        abstract="...",
        published=datetime(2020, 1, 1, tzinfo=UTC),
        updated=datetime(2020, 1, 1, tzinfo=UTC),
        primary_category="cs.CL",
        categories=["cs.CL"],
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}v{version}",
    )


class FakeArxiv:
    """Stands in for ArxivClient and counts how often the 'network' is used."""

    def __init__(self, search_ids: list[str]):
        self.calls = 0
        self._search_ids = search_ids

    def fetch_by_ids(self, ids):
        self.calls += 1
        return [make_paper(i) for i in ids]

    def search(self, query, max_results):
        self.calls += 1
        return [make_paper(i) for i in self._search_ids][:max_results]


@pytest.fixture
def http():
    # Every URL answers with a tiny valid-looking PDF whose bytes depend on the URL.
    handler = lambda req: httpx.Response(200, content=b"%PDF-1.4 " + str(req.url).encode())  # noqa: E731
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        yield client


@pytest.fixture(autouse=True)
def small_corpus(monkeypatch):
    # Two seeds and one topic query keep the tests small and readable.
    monkeypatch.setattr(bc, "SEEDS", [("1111.0001", "rag", "a"), ("1111.0002", "agents", "b")])
    monkeypatch.setattr(bc, "TOPIC_QUERIES", [("rag", "q")])


def run(tmp_path, arxiv, http, target=4):
    return build_corpus(tmp_path, arxiv, http, target_size=target, pause=lambda s: None)


def test_first_run_downloads_seeds_then_fills_with_search(tmp_path, http):
    report = run(tmp_path, FakeArxiv(["2222.0001", "2222.0002", "2222.0003"]), http)
    assert report.downloaded == 4 and report.skipped == 0 and not report.failed
    manifest = load_manifest(tmp_path / "corpus_manifest.json", bc.SNAPSHOT_VERSION)
    assert len(manifest.entries) == 4
    assert (tmp_path / "pdfs" / "1111.0001v1.pdf").exists()
    assert (tmp_path / "metadata" / "1111.0001v1.json").exists()


def test_second_run_changes_nothing_and_never_calls_arxiv(tmp_path, http):
    run(tmp_path, FakeArxiv(["2222.0001", "2222.0002"]), http)
    before = (tmp_path / "corpus_manifest.json").read_bytes()

    second = FakeArxiv(["2222.0001", "2222.0002"])
    report = run(tmp_path, second, http)

    assert report.downloaded == 0 and report.skipped == 4
    assert second.calls == 0  # frozen: the manifest answers, arXiv is not asked
    assert (tmp_path / "corpus_manifest.json").read_bytes() == before


def test_corrupted_pdf_is_downloaded_again(tmp_path, http):
    run(tmp_path, FakeArxiv(["2222.0001", "2222.0002"]), http)
    (tmp_path / "pdfs" / "1111.0001v1.pdf").write_bytes(b"corrupted")

    report = run(tmp_path, FakeArxiv([]), http)

    assert report.downloaded == 1 and report.skipped == 3
    assert (tmp_path / "pdfs" / "1111.0001v1.pdf").read_bytes().startswith(b"%PDF")


def test_one_failed_paper_does_not_stop_the_run(tmp_path):
    def handler(req):
        if "1111.0001" in str(req.url):
            return httpx.Response(404)
        return httpx.Response(200, content=b"%PDF-1.4 ok")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        report = run(tmp_path, FakeArxiv([]), client, target=2)

    assert report.failed == ["1111.0001v1"]
    assert report.downloaded == 1
