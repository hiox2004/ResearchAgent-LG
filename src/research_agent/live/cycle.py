"""One live-corpus cycle: fetch new arXiv papers, then index them, then leave a stamp.

What: `run_cycle` calls `update_live` (feed.py) to add recent papers to the live manifest, then
`index_live` (index.py) to chunk and embed them. It skips the indexing step when the feed found
nothing new and an index already exists. After a successful indexing step it writes a stamp file,
data/live/index_stamp.txt, holding the time and the chunk count. `read_stamp` reads that file back.
Why: a daily schedule needs one function that does the whole job, and running servers need a
cheap way to notice that the index changed. The stamp is that signal: the API and the MCP server
compare the stamp they saw at build time with the current one on each request, and rebuild their
live service only when it differs. How it fits: scripts/live_cycle.py and the job handler in
jobs/handlers.py both call run_cycle. Every network and model dependency is injected, so the tests
run offline with fakes.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from qdrant_client import QdrantClient

from research_agent.ingestion.arxiv_client import ArxivClient
from research_agent.ingestion.downloader import download_pdf
from research_agent.ingestion.downloader import make_client as make_http
from research_agent.ingestion.parse import parse_pdf
from research_agent.live.feed import (
    LIVE_SNAPSHOT_VERSION,
    Downloader,
    LiveReport,
    PaperSearch,
    live_dir,
    live_manifest_path,
    update_live,
)
from research_agent.live.index import LiveIndexReport, index_live
from research_agent.models.base import Embedder
from research_agent.observability.logs import get_logger
from research_agent.provenance.corpus_manifest import load_manifest
from research_agent.schemas import Block

log = get_logger(__name__)

# Concept: the stamp file name. It sits beside the live manifest, under data/live, so it is
# clearly part of the live corpus and never part of the frozen one (ADR 001).
STAMP_FILENAME = "index_stamp.txt"

# Concept: the paper count inside a stamp ("... papers=12"). Reading it back tells the cycle
# whether the stamp still covers every paper in the manifest.
_PAPERS_RE = re.compile(r"papers=(\d+)")


# Concept: the result object. It merges the two step reports into the few numbers an operator
# (or a scheduled job log) needs. `index_summary` explains a skipped indexing step in plain words.
@dataclass
class CycleReport:
    added: int = 0
    skipped: int = 0
    failed: list[str] = field(default_factory=list)
    index_ran: bool = False  # True when index_live was called this cycle
    chunks_embedded: int = 0  # chunks written to the vector index by this cycle
    index_summary: str = ""  # what the indexing step said, or why it was skipped
    stamp: str | None = None  # the stamp text in force after this cycle, None if there is none

    def summary(self) -> str:
        feed = f"feed: {self.added} added, {self.skipped} skipped, {len(self.failed)} failed"
        return f"{feed} | index: {self.index_summary}"


def stamp_path(data_dir: Path) -> Path:
    """Where the stamp lives: data/live/index_stamp.txt."""
    return live_dir(data_dir) / STAMP_FILENAME


def read_stamp(data_dir: Path) -> str | None:
    """The stamp text (ISO time and chunk count), or None when no index has been stamped yet.

    Concept: the text itself is the signal. Servers compare two strings for equality, so they
    need no clock and no parsing. A missing or blank file means "no index yet", which is None.
    """
    path = stamp_path(data_dir)
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8").strip()
    return text or None


def write_stamp(data_dir: Path, chunks: int, papers: int, now: datetime | None = None) -> str:
    """Write the stamp and return its text: UTC time to the second, chunk count, paper count."""
    moment = now or datetime.now(UTC)
    text = f"{moment.astimezone(UTC).isoformat(timespec='seconds')} chunks={chunks} papers={papers}"
    path = stamp_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Concept: write to a temporary file, then rename. A server reading at the same moment sees
    # either the old stamp or the new one, never a half-written line.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(path)
    return text


def run_cycle(
    data_dir: Path,
    *,
    categories: list[str],
    days: int,
    max_results: int,
    search: PaperSearch | None = None,
    embedder: Embedder | None = None,
    client: QdrantClient | None = None,
    parse: Callable[[Path], list[Block]] = parse_pdf,
    http: httpx.Client | None = None,
    download: Downloader = download_pdf,
    pause: Callable[[float], None] = time.sleep,
) -> CycleReport:
    """Fetch the last `days` of papers, add the new ones, and index them if anything changed.

    Concept: the embedder and the Qdrant client are created only when indexing actually runs.
    On a quiet day (nothing new, index present) the cycle makes no model and no database object,
    so a daily run costs one arXiv query and nothing more.
    """
    since = datetime.now(UTC) - timedelta(days=days)
    arxiv: PaperSearch = search if search is not None else ArxivClient()

    # Concept: the HTTP client is only opened here when the caller did not pass one. A tidy close
    # in `finally` keeps the connection from leaking when the feed step raises.
    owns_http = http is None
    session = http if http is not None else make_http()
    try:
        feed: LiveReport = update_live(
            data_dir,
            categories,
            since,
            max_results,
            arxiv,
            session,
            download=download,
            pause=pause,
        )
    finally:
        if owns_http:
            session.close()

    report = CycleReport(added=feed.added, skipped=feed.skipped, failed=list(feed.failed))

    # Concept: skip rule. Nothing new AND an index already exists means the vectors are already
    # right, so re-indexing would only cost time. Both conditions are needed: with nothing new but
    # no index yet (for example, a first run that found only papers it had stored earlier), we
    # still index, so the search works.
    # Concept: the stamp also records how many papers the index was built from. The manifest is
    # saved before indexing runs, so a run whose indexing step failed leaves papers that the feed
    # now calls "already known". Comparing the paper counts catches that case: the next quiet run
    # sees more papers than the stamp covers, and indexes them instead of skipping.
    existing = read_stamp(data_dir)
    papers_now = _manifest_papers(data_dir)
    covered = existing is not None and _stamp_papers(existing) == papers_now
    if feed.added == 0 and covered:
        report.index_summary = "skipped, nothing new and the index is already built"
        report.stamp = existing
        log.info("live_cycle_index_skipped", reason="nothing_new")
        return report

    index_report: LiveIndexReport = index_live(
        data_dir,
        embedder if embedder is not None else _default_embedder(),
        client if client is not None else _default_client(),
        parse=parse,
    )
    report.index_ran = True
    report.index_summary = index_report.summary()
    report.chunks_embedded = index_report.index.n_indexed

    # Concept: stamp only when the index really changed, or the stamp no longer matches the papers.
    # A stamp that changed on every daily run would make every server rebuild its service for
    # nothing.
    if index_report.collection and (report.chunks_embedded > 0 or not covered):
        report.stamp = write_stamp(data_dir, index_report.index.n_chunks, papers_now)
    else:
        report.stamp = existing

    log.info("live_cycle_done", summary=report.summary())
    return report


def _manifest_papers(data_dir: Path) -> int:
    """How many papers the live manifest holds right now. Zero when there is no manifest yet."""
    path = live_manifest_path(data_dir)
    if not path.exists():
        return 0
    return len(load_manifest(path, LIVE_SNAPSHOT_VERSION).entries)


def _stamp_papers(text: str) -> int | None:
    """The paper count written in a stamp, or None for an old stamp that has no count."""
    match = _PAPERS_RE.search(text)
    return int(match.group(1)) if match else None


def _default_embedder() -> Embedder:
    # Concept: imported here, not at the top, so importing this module stays cheap. The model
    # file is only read when indexing really runs.
    from research_agent.models.embeddings import FastEmbedder

    return FastEmbedder()


def _default_client() -> QdrantClient:
    from research_agent.retrieval.vector import make_client

    return make_client()
