"""Live corpus feed: find recent arXiv papers and add the new ones to the live manifest.

What: three steps. `fetch_recent` asks arXiv for papers in some categories and keeps
the ones updated since a date. `new_papers` drops the ones already in the live
manifest. `update_live` downloads the rest, records each one, and returns a summary
(added, skipped, failed). Why: the frozen eval corpus must never change (ADR 001), but
the project still needs to know about last week's papers. This module keeps the new
papers in their own place, data/live/, with their own manifest. How it fits: the
script scripts/update_live.py is a thin wrapper around this module. Every network
dependency is injected (the search client, the downloader, the HTTP client, the
pause), so tests run with fakes and never touch arXiv.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import httpx

from research_agent.ingestion.downloader import download_pdf
from research_agent.observability.logs import get_logger
from research_agent.provenance.corpus_manifest import (
    CorpusManifest,
    ManifestEntry,
    load_manifest,
    save_manifest,
)
from research_agent.schemas import Paper

log = get_logger(__name__)

# Concept: the snapshot name for the live corpus. It is deliberately not "eval-snapshot-v1".
# load_manifest() refuses to open a file whose snapshot name differs from the one asked
# for, so the live code can never read or write the frozen manifest by mistake.
LIVE_SNAPSHOT_VERSION = "live"


# Concept: structural typing (Protocol). Any object with a search(query, max_results)
# method fits here. The real ArxivClient fits, and so does a fake in a test. Nothing
# needs to inherit from anything, which keeps the test doubles simple.
class PaperSearch(Protocol):
    def search(self, query: str, max_results: int, sort_by: str = ...) -> list[Paper]: ...


# The shape of download_pdf(): (paper, destination folder, HTTP client) -> (path, sha256).
# Typing it lets a test pass a fake downloader with the same shape.
Downloader = Callable[[Paper, Path, httpx.Client], tuple[Path, str]]


# Concept: the result object. Counts plus the list of failed keys, so the caller (and the
# tests) can check exactly what happened, the same pattern as BuildReport in the frozen builder.
@dataclass
class LiveReport:
    added: int = 0
    skipped: int = 0
    failed: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return f"{self.added} added, {self.skipped} skipped, {len(self.failed)} failed"


def live_dir(data_dir: Path) -> Path:
    """The live corpus folder: data/live under the data dir. Frozen files are never here."""
    # Concept: a separate folder is the cheapest, clearest separation. The live manifest,
    # PDFs and metadata all sit under this one folder, and none of them is the frozen manifest.
    return data_dir / "live"


def live_manifest_path(data_dir: Path) -> Path:
    return live_dir(data_dir) / "corpus_manifest.json"


def live_pdf_dir(data_dir: Path) -> Path:
    return live_dir(data_dir) / "pdfs"


def live_metadata_dir(data_dir: Path) -> Path:
    return live_dir(data_dir) / "metadata"


def fetch_recent(
    categories: list[str],
    since: datetime,
    max_results: int,
    client: PaperSearch,
) -> list[Paper]:
    """Return papers in these categories whose latest version is newer than `since`."""
    if not categories:
        return []
    # Concept: arXiv query syntax. "cat:cs.CL OR cat:cs.IR" matches papers in either category.
    query = " OR ".join(f"cat:{category}" for category in categories)
    # Concept: the search runs through the injected client, so the 3 s delay between requests
    # is enforced by ArxivClient (and the arxiv library under it), not by this code.
    papers = client.search(query, max_results=max_results, sort_by="updated")
    since_utc = _as_utc(since)
    # Concept: filter on `updated`, not `published`. A new version of an old paper is news
    # for the live corpus (ADR 001 says it becomes a new entry), and it shows up as a newer
    # `updated` date with an old `published` date.
    # Design choice: the search is sorted by last-updated date, newest first, so the newest
    # max_results papers are the ones we look at. We still filter here rather than trusting the
    # order alone. A window can still miss papers if more than max_results were updated in it;
    # raise --max-results for busy windows.
    recent = [paper for paper in papers if _as_utc(paper.updated) >= since_utc]
    log.info("live_fetch_recent", categories=categories, returned=len(papers), recent=len(recent))
    return recent


def new_papers(manifest: CorpusManifest, papers: list[Paper]) -> list[Paper]:
    """Keep the papers whose exact edition (key) is not yet in the manifest."""
    # Concept: the key is "<arxiv_id>v<version>". A new version of a stored paper has a new key,
    # so it is kept, and it becomes a new manifest entry as ADR 001 requires. The same key is
    # never added twice, which is what makes re-running the update harmless.
    seen: set[str] = set()
    fresh: list[Paper] = []
    for paper in papers:
        if manifest.has(paper.key) or paper.key in seen:
            continue
        seen.add(paper.key)
        fresh.append(paper)
    return fresh


def plan_live(
    data_dir: Path,
    categories: list[str],
    since: datetime,
    max_results: int,
    client: PaperSearch,
) -> list[Paper]:
    """Dry run: which papers would be added. Reads the live manifest; no downloads or writes."""
    manifest = load_manifest(live_manifest_path(data_dir), LIVE_SNAPSHOT_VERSION)
    return new_papers(manifest, fetch_recent(categories, since, max_results, client))


def update_live(
    data_dir: Path,
    categories: list[str],
    since: datetime,
    max_results: int,
    client: PaperSearch,
    http: httpx.Client,
    download: Downloader = download_pdf,
    pause: Callable[[float], None] = time.sleep,
    pause_seconds: float = 3.0,
) -> LiveReport:
    """Fetch recent papers and add the new ones to the live manifest. Safe to re-run."""
    manifest_path = live_manifest_path(data_dir)
    manifest = load_manifest(manifest_path, LIVE_SNAPSHOT_VERSION)
    report = LiveReport()
    query = f"live:{'+'.join(categories)}"

    papers = fetch_recent(categories, since, max_results, client)
    fresh = new_papers(manifest, papers)
    # Papers that were already stored are skipped, and they count as skipped.
    report.skipped = len(papers) - len(fresh)

    for paper in fresh:
        # Concept: one bad paper must not stop the run (the same rule as the frozen builder).
        # The failure is recorded under its key and the loop goes on. The paper is not in the
        # manifest, so the next run tries it again.
        try:
            path, sha256 = download(paper, live_pdf_dir(data_dir), http)
            _write_metadata(paper, data_dir)
            manifest.add(
                ManifestEntry(
                    arxiv_id=paper.arxiv_id,
                    arxiv_version=paper.arxiv_version,
                    published=paper.published,
                    pdf_sha256=sha256,
                    # Relative to the live folder, with forward slashes, so the live manifest
                    # is self-contained and reads the same on Windows.
                    pdf_path=path.relative_to(live_dir(data_dir)).as_posix(),
                    fetched_at=datetime.now(UTC),
                    query=query,
                    source_type="paper",
                )
            )
            report.added += 1
            # Saving after each paper means a crash loses at most one paper of work.
            save_manifest(manifest, manifest_path)
        except Exception as exc:  # noqa: BLE001 - deliberate: record and continue
            log.error("live_paper_failed", key=paper.key, error=str(exc))
            report.failed.append(paper.key)
        # Concept: politeness. arXiv asks for at least 3 s between requests, and PDF downloads
        # are requests too, so we pause after each one. Tests pass a no-op pause.
        pause(pause_seconds)

    log.info("live_update_done", summary=report.summary(), corpus_size=len(manifest.entries))
    return report


def _write_metadata(paper: Paper, data_dir: Path) -> None:
    """Store the paper's metadata beside the live PDFs, so titles can be read without arXiv."""
    meta_dir = live_metadata_dir(data_dir)
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / f"{paper.key}.json").write_text(paper.model_dump_json(indent=2), encoding="utf-8")


def _as_utc(moment: datetime) -> datetime:
    """Treat a naive datetime as UTC, so it can be compared with the timezone-aware arXiv dates."""
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment
