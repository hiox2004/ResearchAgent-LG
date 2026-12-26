"""Tests for the live cycle: run_cycle, the index stamp, and the job handler.

What this checks: one cycle adds new papers and indexes them; a quiet cycle (nothing new, index
already built) skips indexing and does not touch the embedder; the stamp is written after an
indexing run, changes when new vectors arrive, and is read back as None when absent; the job
handler validates its payload and runs through the job queue like any other job.
Why it matters: the daily schedule runs this with no one watching, so a wrong skip rule or a
stamp that never changes would either waste time or leave running servers stale.
How: a fake arXiv client, a fake downloader that writes bytes instead of fetching, a fake PDF
reader, an in-memory Qdrant client and a counting fake embedder. Nothing touches the network.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from qdrant_client import QdrantClient

from research_agent.jobs.handlers import LIVE_CYCLE_KIND, default_handlers, live_cycle_handler
from research_agent.jobs.store import JobStore
from research_agent.jobs.worker import run_until_empty
from research_agent.live.cycle import CycleReport, read_stamp, run_cycle, stamp_path, write_stamp
from research_agent.live.feed import live_pdf_dir
from research_agent.schemas import Block, Paper

NOW = datetime.now(UTC)
CATEGORIES = ["cs.CL", "cs.IR"]


class CountingEmbedder:
    """A fake Embedder that counts calls. A quiet cycle must leave the count unchanged."""

    name = "fakeembed"
    dim = 4

    def __init__(self) -> None:
        self.calls = 0

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[float(len(text)), 1.0, 0.0, 0.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


def make_paper(arxiv_id: str) -> Paper:
    return Paper(
        arxiv_id=arxiv_id,
        arxiv_version=1,
        title=f"Paper {arxiv_id}",
        authors=["Ada Example"],
        abstract="An abstract.",
        published=NOW,
        updated=NOW,
        primary_category="cs.CL",
        categories=["cs.CL"],
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}v1",
    )


class FakeSearch:
    """Stands in for ArxivClient. Returns whatever papers the test currently holds."""

    def __init__(self, papers: list[Paper]) -> None:
        self.papers = papers

    def search(self, query: str, max_results: int, sort_by: str = "updated") -> list[Paper]:
        return list(self.papers)


def fake_download(paper: Paper, dest_dir: Path, client: httpx.Client) -> tuple[Path, str]:
    """Writes a tiny file where the real downloader would, so no network is used."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / f"{paper.key}.pdf"
    path.write_bytes(b"%PDF-1.4 fake\n")
    return path, "e" * 64


def fake_parse(pdf: Path) -> list[Block]:
    return [
        Block(page=1, text="Introduction", font_size=14.0, is_heading=True),
        Block(
            page=1,
            text=f"Paragraph one of {pdf.stem} explains live retrieval in some detail.",
            font_size=10.0,
            is_heading=False,
        ),
    ]


def cycle(
    data_dir: Path,
    search: FakeSearch,
    embedder: CountingEmbedder,
    qdrant: QdrantClient,
    http: httpx.Client | None = None,
) -> CycleReport:
    return run_cycle(
        data_dir,
        categories=CATEGORIES,
        days=7,
        max_results=25,
        search=search,
        embedder=embedder,
        client=qdrant,
        parse=fake_parse,
        http=http if http is not None else httpx.Client(),
        download=fake_download,
        pause=lambda _seconds: None,
    )


@pytest.fixture
def qdrant() -> QdrantClient:
    return QdrantClient(":memory:")


def test_first_cycle_adds_indexes_and_writes_the_stamp(tmp_path: Path, qdrant: QdrantClient):
    embedder = CountingEmbedder()
    search = FakeSearch([make_paper("2601.00001"), make_paper("2601.00002")])

    report = cycle(tmp_path, search, embedder, qdrant)

    assert report.added == 2
    assert report.index_ran is True
    assert report.chunks_embedded > 0
    assert embedder.calls > 0
    stamp = read_stamp(tmp_path)
    assert stamp is not None
    assert stamp == report.stamp
    assert "chunks=" in stamp
    assert stamp_path(tmp_path) == tmp_path / "live" / "index_stamp.txt"
    assert "2 added" in report.summary()


def test_quiet_cycle_skips_indexing_and_keeps_the_stamp(tmp_path: Path, qdrant: QdrantClient):
    embedder = CountingEmbedder()
    search = FakeSearch([make_paper("2601.00001")])
    cycle(tmp_path, search, embedder, qdrant)
    calls_after_first = embedder.calls
    stamp_after_first = read_stamp(tmp_path)

    # Nothing new: the same paper comes back, and the index already exists.
    report = cycle(tmp_path, search, embedder, qdrant)

    assert report.added == 0
    assert report.skipped == 1
    assert report.index_ran is False
    assert embedder.calls == calls_after_first  # the model was never asked again
    assert read_stamp(tmp_path) == stamp_after_first
    assert "skipped" in report.summary()


def test_new_papers_change_the_stamp(tmp_path: Path, qdrant: QdrantClient):
    embedder = CountingEmbedder()
    search = FakeSearch([make_paper("2601.00001")])
    cycle(tmp_path, search, embedder, qdrant)
    before = read_stamp(tmp_path)

    search.papers = [make_paper("2601.00001"), make_paper("2601.00002")]
    report = cycle(tmp_path, search, embedder, qdrant)

    assert report.added == 1
    assert report.index_ran is True
    assert read_stamp(tmp_path) != before


def test_no_papers_at_all_indexes_nothing_and_writes_no_stamp(tmp_path: Path, qdrant: QdrantClient):
    embedder = CountingEmbedder()

    report = cycle(tmp_path, FakeSearch([]), embedder, qdrant)

    # Index step runs (there is no index yet), but it has nothing to add, so there is no stamp.
    assert report.index_ran is True
    assert report.stamp is None
    assert read_stamp(tmp_path) is None
    assert embedder.calls == 0


def test_read_stamp_is_none_when_missing_and_round_trips(tmp_path: Path):
    assert read_stamp(tmp_path) is None

    text = write_stamp(tmp_path, 42, 3, now=datetime(2026, 12, 26, 9, 30, tzinfo=UTC))

    assert text == "2026-12-26T09:30:00+00:00 chunks=42 papers=3"
    assert read_stamp(tmp_path) == text


def test_stamp_write_is_atomic_and_overwrites(tmp_path: Path):
    write_stamp(tmp_path, 1, 1, now=datetime(2026, 1, 1, tzinfo=UTC))
    write_stamp(tmp_path, 2, 2, now=datetime(2026, 1, 2, tzinfo=UTC))

    assert read_stamp(tmp_path) == "2026-01-02T00:00:00+00:00 chunks=2 papers=2"
    assert not (tmp_path / "live" / "index_stamp.tmp").exists()


def test_failed_indexing_is_retried_on_the_next_quiet_run(tmp_path: Path, qdrant: QdrantClient):
    # Concept: the scenario the paper-count check exists for. Run 1 indexes paper A. Run 2 adds
    # paper B to the manifest, but the embedder fails, so the cycle raises. Run 3 finds nothing
    # new from arXiv. Without the paper count it would skip, and paper B would never be indexed.
    embedder = CountingEmbedder()
    search = FakeSearch([make_paper("2601.00001")])
    cycle(tmp_path, search, embedder, qdrant)

    search.papers = [make_paper("2601.00001"), make_paper("2601.00002")]

    class BrokenEmbedder(CountingEmbedder):
        def embed_passages(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("model unavailable")

    with pytest.raises(RuntimeError):
        cycle(tmp_path, search, BrokenEmbedder(), qdrant)  # type: ignore[arg-type]

    search.papers = [make_paper("2601.00001"), make_paper("2601.00002")]  # nothing new this time
    report = cycle(tmp_path, search, embedder, qdrant)

    assert report.added == 0
    assert report.index_ran is True
    assert report.chunks_embedded > 0
    assert "papers=2" in (read_stamp(tmp_path) or "")


def test_run_cycle_never_touches_the_frozen_manifest(tmp_path: Path, qdrant: QdrantClient):
    embedder = CountingEmbedder()
    cycle(tmp_path, FakeSearch([make_paper("2601.00001")]), embedder, qdrant)

    assert not (tmp_path / "corpus_manifest.json").exists()
    assert live_pdf_dir(tmp_path).exists()


# --- the job handler -----------------------------------------------------------------------------


class FakeCycle:
    """Records the arguments the handler passes, and returns a fixed report."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, data_dir: Path, **kwargs: Any) -> CycleReport:
        self.calls.append({"data_dir": data_dir, **kwargs})
        return CycleReport(added=2, skipped=1, failed=["bad1v1"], index_ran=True, chunks_embedded=9)


def test_handler_uses_defaults_and_returns_plain_counts(tmp_path: Path):
    fake = FakeCycle()

    result = live_cycle_handler({}, cycle=fake, data_dir=tmp_path)

    assert fake.calls == [
        {
            "data_dir": tmp_path,
            "categories": ["cs.CL", "cs.IR", "cs.LG"],
            "days": 7,
            "max_results": 25,
        }
    ]
    assert result["added"] == 2
    assert result["failed"] == ["bad1v1"]
    assert result["chunks_embedded"] == 9
    assert result["summary"].startswith("feed: 2 added")


def test_handler_passes_payload_values_through(tmp_path: Path):
    fake = FakeCycle()

    live_cycle_handler(
        {"categories": ["cs.AI"], "days": 3, "max_results": 5}, cycle=fake, data_dir=tmp_path
    )

    assert fake.calls[0]["categories"] == ["cs.AI"]
    assert fake.calls[0]["days"] == 3
    assert fake.calls[0]["max_results"] == 5


@pytest.mark.parametrize(
    "payload",
    [
        {"categories": "cs.CL"},  # a bare string would be split into characters
        {"categories": [1, 2]},
        {"days": 0},
        {"days": "7"},
        {"max_results": True},
    ],
)
def test_handler_rejects_bad_payloads_before_running(tmp_path: Path, payload: dict[str, Any]):
    fake = FakeCycle()

    with pytest.raises(ValueError):
        live_cycle_handler(payload, cycle=fake, data_dir=tmp_path)
    assert fake.calls == []


def test_registry_runs_through_the_job_queue(tmp_path: Path):
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.submit(LIVE_CYCLE_KIND, {"days": 2})
    store.submit("no_such_kind", {})
    fake = FakeCycle()

    touched = run_until_empty(store, default_handlers(cycle=fake, data_dir=tmp_path))

    assert [job.state for job in touched] == ["succeeded", "failed"]
    assert touched[0].result is not None and touched[0].result["added"] == 2
    assert fake.calls[0]["days"] == 2
    assert "no handler" in (touched[1].last_error or "")


def test_a_failing_cycle_is_recorded_as_a_job_failure(tmp_path: Path):
    def boom(data_dir: Path, **kwargs: Any) -> CycleReport:
        raise ConnectionError("arXiv is down")

    store = JobStore(tmp_path / "jobs.sqlite3")
    store.submit(LIVE_CYCLE_KIND, {})

    touched = run_until_empty(store, default_handlers(cycle=boom, data_dir=tmp_path))

    assert touched[-1].state == "failed"
    assert "arXiv is down" in (touched[-1].last_error or "")
