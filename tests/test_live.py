"""Tests for the live corpus: feed.py (fetch, dedupe, update) and digest.py (weekly list).

What this checks: recent papers are kept and old ones dropped, a second run adds nothing,
a failing paper is recorded and does not stop the run, the frozen manifest file is never
read or written, and the digest filters by date and topic.
Why it matters: the live corpus must stay idempotent and must never leak into the frozen
eval corpus (ADR 001). A silent duplicate or a touched frozen manifest would corrupt results.
How: a fake search client and a fake downloader stand in for arXiv and the network, the
pause is a no-op, and tmp_path gives each test its own folder. No test makes a network call.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from research_agent.live.digest import weekly_digest
from research_agent.live.feed import (
    LIVE_SNAPSHOT_VERSION,
    fetch_recent,
    live_manifest_path,
    live_pdf_dir,
    new_papers,
    plan_live,
    update_live,
)
from research_agent.provenance.corpus_manifest import (
    CorpusManifest,
    ManifestEntry,
    load_manifest,
    save_manifest,
)
from research_agent.schemas import Paper

NOW = datetime(2026, 12, 20, tzinfo=UTC)
SINCE = NOW - timedelta(days=7)
CATEGORIES = ["cs.CL", "cs.IR"]
PDF_BYTES = b"%PDF-1.4\n% fake live body\n%%EOF\n"


def make_paper(
    arxiv_id: str,
    version: int = 1,
    updated: datetime = NOW,
    title: str = "A paper",
    published: datetime | None = None,
) -> Paper:
    return Paper(
        arxiv_id=arxiv_id,
        arxiv_version=version,
        title=title,
        authors=["Ada Example"],
        abstract="An abstract.",
        published=published or updated,
        updated=updated,
        primary_category="cs.CL",
        categories=["cs.CL"],
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}v{version}",
    )


class FakeSearchClient:
    """Stands in for ArxivClient. Returns canned papers and records each query it was asked."""

    def __init__(self, papers: list[Paper]) -> None:
        self._papers = papers
        self.queries: list[tuple[str, int]] = []
        self.sort_by = ""

    def search(self, query: str, max_results: int, sort_by: str = "relevance") -> list[Paper]:
        self.queries.append((query, max_results))
        self.sort_by = sort_by
        return list(self._papers)


class FakeDownloader:
    """Stands in for download_pdf(). Writes a real file so the path logic is exercised.

    Keys listed in `fail_keys` raise, to test that one failure does not stop the run.
    """

    def __init__(self, fail_keys: set[str] | None = None) -> None:
        self.fail_keys = fail_keys or set()
        self.calls: list[str] = []

    def __call__(self, paper: Paper, dest_dir: Path, client: httpx.Client) -> tuple[Path, str]:
        self.calls.append(paper.key)
        if paper.key in self.fail_keys:
            raise ValueError(f"{paper.key}: simulated download failure")
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / f"{paper.key}.pdf"
        path.write_bytes(PDF_BYTES + paper.key.encode())
        return path, f"sha-{paper.key}"


def no_network_http() -> httpx.Client:
    # Any real request would fail loudly. The fake downloader never uses this client anyway.
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected network call to {request.url}")

    return httpx.Client(transport=httpx.MockTransport(handler))


def no_pause(_seconds: float) -> None:
    return None


# ---- fetch_recent and new_papers ----


def test_fetch_recent_keeps_only_papers_updated_since(tmp_path):
    recent = make_paper("2612.00001", updated=NOW - timedelta(days=1))
    old = make_paper("2601.00002", updated=NOW - timedelta(days=60))
    client = FakeSearchClient([recent, old])

    papers = fetch_recent(CATEGORIES, SINCE, max_results=10, client=client)

    assert [p.arxiv_id for p in papers] == ["2612.00001"]


def test_fetch_recent_builds_category_query_and_passes_max_results():
    client = FakeSearchClient([])

    fetch_recent(["cs.CL", "cs.LG"], SINCE, max_results=12, client=client)

    assert client.queries == [("cat:cs.CL OR cat:cs.LG", 12)]


def test_new_papers_skips_keys_already_in_manifest():
    manifest = CorpusManifest(snapshot_version=LIVE_SNAPSHOT_VERSION)
    manifest.add(
        ManifestEntry(
            arxiv_id="2612.00001",
            arxiv_version=1,
            published=NOW,
            pdf_sha256="x" * 64,
            pdf_path="pdfs/2612.00001v1.pdf",
            fetched_at=NOW,
            query="live:cs.CL",
        )
    )
    papers = [make_paper("2612.00001"), make_paper("2612.00002")]

    assert [p.key for p in new_papers(manifest, papers)] == ["2612.00002v1"]


def test_new_version_of_stored_paper_is_a_new_entry():
    # ADR 001: a new arXiv version is a new manifest entry, never an overwrite.
    manifest = CorpusManifest(snapshot_version=LIVE_SNAPSHOT_VERSION)
    manifest.add(
        ManifestEntry(
            arxiv_id="2612.00001",
            arxiv_version=1,
            published=NOW,
            pdf_sha256="x" * 64,
            pdf_path="pdfs/2612.00001v1.pdf",
            fetched_at=NOW,
            query="live:cs.CL",
        )
    )
    v2 = make_paper("2612.00001", version=2)

    assert [p.key for p in new_papers(manifest, [v2])] == ["2612.00001v2"]


# ---- update_live ----


def test_update_adds_new_papers_and_records_them(tmp_path):
    data_dir = tmp_path / "data"
    papers = [make_paper("2612.00001", title="Retrieval"), make_paper("2612.00002")]
    downloader = FakeDownloader()

    report = update_live(
        data_dir,
        CATEGORIES,
        SINCE,
        25,
        FakeSearchClient(papers),
        no_network_http(),
        download=downloader,
        pause=no_pause,
    )

    assert (report.added, report.skipped, report.failed) == (2, 0, [])
    manifest = load_manifest(live_manifest_path(data_dir), LIVE_SNAPSHOT_VERSION)
    assert set(manifest.entries) == {"2612.00001v1", "2612.00002v1"}
    entry = manifest.get("2612.00001v1")
    assert entry is not None
    assert entry.source_type == "paper"
    assert entry.pdf_path == "pdfs/2612.00001v1.pdf"
    assert entry.pdf_sha256 == "sha-2612.00001v1"
    assert (data_dir / "live" / "pdfs" / "2612.00001v1.pdf").is_file()
    assert (data_dir / "live" / "metadata" / "2612.00001v1.json").is_file()


def test_rerun_is_idempotent_and_adds_nothing(tmp_path):
    data_dir = tmp_path / "data"
    papers = [make_paper("2612.00001"), make_paper("2612.00002")]
    first = FakeDownloader()
    update_live(
        data_dir,
        CATEGORIES,
        SINCE,
        25,
        FakeSearchClient(papers),
        no_network_http(),
        download=first,
        pause=no_pause,
    )
    manifest_before = live_manifest_path(data_dir).read_bytes()

    second = FakeDownloader()
    report = update_live(
        data_dir,
        CATEGORIES,
        SINCE,
        25,
        FakeSearchClient(papers),
        no_network_http(),
        download=second,
        pause=no_pause,
    )

    assert (report.added, report.skipped, report.failed) == (0, 2, [])
    assert second.calls == []  # nothing was downloaded the second time
    assert live_manifest_path(data_dir).read_bytes() == manifest_before


def test_failed_paper_is_recorded_and_run_continues(tmp_path):
    data_dir = tmp_path / "data"
    papers = [make_paper("2612.00001"), make_paper("2612.00002"), make_paper("2612.00003")]

    report = update_live(
        data_dir,
        CATEGORIES,
        SINCE,
        25,
        FakeSearchClient(papers),
        no_network_http(),
        download=FakeDownloader(fail_keys={"2612.00002v1"}),
        pause=no_pause,
    )

    assert report.added == 2
    assert report.failed == ["2612.00002v1"]
    manifest = load_manifest(live_manifest_path(data_dir), LIVE_SNAPSHOT_VERSION)
    assert "2612.00002v1" not in manifest.entries
    assert "2612.00003v1" in manifest.entries


def test_failed_paper_is_retried_on_next_run(tmp_path):
    data_dir = tmp_path / "data"
    papers = [make_paper("2612.00001")]
    update_live(
        data_dir,
        CATEGORIES,
        SINCE,
        25,
        FakeSearchClient(papers),
        no_network_http(),
        download=FakeDownloader(fail_keys={"2612.00001v1"}),
        pause=no_pause,
    )

    report = update_live(
        data_dir,
        CATEGORIES,
        SINCE,
        25,
        FakeSearchClient(papers),
        no_network_http(),
        download=FakeDownloader(),
        pause=no_pause,
    )

    assert (report.added, report.failed) == (1, [])


def test_update_pauses_between_downloads(tmp_path):
    waits: list[float] = []
    update_live(
        tmp_path / "data",
        CATEGORIES,
        SINCE,
        25,
        FakeSearchClient([make_paper("2612.00001"), make_paper("2612.00002")]),
        no_network_http(),
        download=FakeDownloader(),
        pause=waits.append,
        pause_seconds=3.0,
    )

    assert waits == [3.0, 3.0]


def test_frozen_manifest_is_never_touched(tmp_path):
    data_dir = tmp_path / "data"
    frozen_path = data_dir / "corpus_manifest.json"
    frozen_path.parent.mkdir(parents=True)
    frozen = CorpusManifest(snapshot_version="eval-snapshot-v1")
    frozen.add(
        ManifestEntry(
            arxiv_id="2005.11401",
            arxiv_version=4,
            published=NOW,
            pdf_sha256="a" * 64,
            pdf_path="pdfs/2005.11401v4.pdf",
            fetched_at=NOW,
            query="seed:rag",
        )
    )
    save_manifest(frozen, frozen_path)
    frozen_bytes = frozen_path.read_bytes()

    update_live(
        data_dir,
        CATEGORIES,
        SINCE,
        25,
        FakeSearchClient([make_paper("2612.00001")]),
        no_network_http(),
        download=FakeDownloader(),
        pause=no_pause,
    )

    assert live_manifest_path(data_dir) != frozen_path
    assert live_pdf_dir(data_dir) != data_dir / "pdfs"
    assert frozen_path.read_bytes() == frozen_bytes
    assert (data_dir / "live" / "corpus_manifest.json").read_bytes() != frozen_bytes
    # The live manifest must not carry the frozen snapshot name.
    live = json.loads(live_manifest_path(data_dir).read_text(encoding="utf-8"))
    assert live["snapshot_version"] == LIVE_SNAPSHOT_VERSION


def test_plan_live_lists_new_papers_without_writing(tmp_path):
    data_dir = tmp_path / "data"

    planned = plan_live(
        data_dir, CATEGORIES, SINCE, 25, FakeSearchClient([make_paper("2612.00001")])
    )

    assert [p.key for p in planned] == ["2612.00001v1"]
    assert not live_manifest_path(data_dir).exists()
    assert not (data_dir / "live").exists()


# ---- weekly_digest ----


def _entry(arxiv_id: str, published: datetime, fetched: datetime, query: str) -> ManifestEntry:
    return ManifestEntry(
        arxiv_id=arxiv_id,
        arxiv_version=1,
        published=published,
        pdf_sha256="c" * 64,
        pdf_path=f"pdfs/{arxiv_id}v1.pdf",
        fetched_at=fetched,
        query=query,
    )


@pytest.fixture
def digest_setup(tmp_path):
    manifest = CorpusManifest(snapshot_version=LIVE_SNAPSHOT_VERSION)
    manifest.add(_entry("2612.00001", NOW - timedelta(days=1), NOW, "live:cs.CL"))
    manifest.add(_entry("2612.00002", NOW - timedelta(days=2), NOW, "live:cs.IR"))
    manifest.add(
        _entry("2601.00003", NOW - timedelta(days=90), NOW - timedelta(days=90), "live:cs.CL")
    )
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "2612.00001v1.json").write_text(
        json.dumps({"title": "Retrieval for Agents"}), encoding="utf-8"
    )
    return manifest, meta


def test_digest_returns_only_recent_entries_as_plain_dicts(digest_setup):
    manifest, meta = digest_setup

    rows = weekly_digest(manifest, SINCE, metadata_dir=meta)

    assert [r["arxiv_id"] for r in rows] == ["2612.00001", "2612.00002"]
    first = rows[0]
    assert set(first) == {"arxiv_id", "version", "published", "url", "title"}
    assert first["version"] == 1
    assert first["url"] == "https://arxiv.org/abs/2612.00001v1"
    assert first["title"] == "Retrieval for Agents"
    assert rows[1]["title"] == ""  # no metadata file, so no title


def test_digest_filters_by_topic_on_title_or_query(digest_setup):
    manifest, meta = digest_setup

    by_title = weekly_digest(manifest, SINCE, topic="agents", metadata_dir=meta)
    by_query = weekly_digest(manifest, SINCE, topic="CS.IR", metadata_dir=meta)

    assert [r["arxiv_id"] for r in by_title] == ["2612.00001"]
    assert [r["arxiv_id"] for r in by_query] == ["2612.00002"]


def test_digest_includes_old_paper_fetched_recently(tmp_path):
    manifest = CorpusManifest(snapshot_version=LIVE_SNAPSHOT_VERSION)
    manifest.add(_entry("2601.00003", NOW - timedelta(days=90), NOW, "live:cs.CL"))

    rows = weekly_digest(manifest, SINCE)

    assert [r["arxiv_id"] for r in rows] == ["2601.00003"]


def test_digest_handles_naive_since(digest_setup):
    manifest, _ = digest_setup

    rows = weekly_digest(manifest, datetime(2026, 12, 13))

    assert len(rows) == 2


def test_feed_asks_for_newest_first() -> None:
    """The feed must sort newest-first, or a date window sees only a relevance sample."""
    client = FakeSearchClient([])
    fetch_recent(["cs.CL"], datetime(2026, 1, 1, tzinfo=UTC), 5, client)
    assert client.sort_by == "updated"
