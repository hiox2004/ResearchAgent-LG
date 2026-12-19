"""Build (or resume) the frozen eval corpus.

What: the orchestration that ties the pieces together. For each paper it decides
"skip, or download", stores the PDF and its metadata, and records the result in
the corpus manifest. Why: the individual pieces (arXiv client, downloader,
manifest) each do one job; something has to apply the rules between them. The
rule that matters most is idempotency: running this twice must change nothing.
How it fits: scripts/fetch_papers.py is a thin command-line wrapper around
build_corpus(). Keeping the logic here, in the package, means it can be tested
with fake clients and no network.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx

from research_agent.ingestion.arxiv_client import ArxivClient
from research_agent.ingestion.downloader import download_pdf, is_up_to_date
from research_agent.ingestion.seeds import SEEDS, SNAPSHOT_VERSION, TOPIC_QUERIES
from research_agent.observability.logs import get_logger
from research_agent.provenance.corpus_manifest import (
    CorpusManifest,
    ManifestEntry,
    load_manifest,
    save_manifest,
)
from research_agent.schemas import Paper

log = get_logger(__name__)


# Concept: a result object. Returning counts (instead of only printing them) lets
# the caller, and the tests, check exactly what happened.
@dataclass
class BuildReport:
    downloaded: int = 0
    skipped: int = 0
    failed: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return f"{self.downloaded} downloaded, {self.skipped} skipped, {len(self.failed)} failed"


def _already_stored(manifest: CorpusManifest, data_dir: Path, arxiv_id: str) -> bool:
    """True if some edition of this paper is in the manifest and its file is intact."""
    # Concept: the manifest is the source of truth. If we already hold ANY edition of
    # this paper, the frozen corpus is not allowed to quietly swap it for a newer one
    # (ADR 001). So we match on arxiv_id alone, and never ask arXiv about it again.
    for entry in manifest.entries.values():
        if entry.arxiv_id == arxiv_id:
            return is_up_to_date(data_dir / entry.pdf_path, entry.pdf_sha256)
    return False


def _store_paper(
    paper: Paper,
    query: str,
    manifest: CorpusManifest,
    data_dir: Path,
    http: httpx.Client,
) -> None:
    """Download one paper, write its metadata, and record it in the manifest."""
    path, sha256 = download_pdf(paper, data_dir / "pdfs", http)
    # Metadata sits beside the PDFs so a human (or a later phase) can read titles and
    # dates without opening arXiv again. Named by key, like the PDF.
    meta_dir = data_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / f"{paper.key}.json").write_text(paper.model_dump_json(indent=2), encoding="utf-8")

    manifest.add(
        ManifestEntry(
            arxiv_id=paper.arxiv_id,
            arxiv_version=paper.arxiv_version,
            published=paper.published,
            pdf_sha256=sha256,
            # as_posix() gives forward slashes so the manifest is identical on Windows.
            pdf_path=path.relative_to(data_dir).as_posix(),
            fetched_at=datetime.now(UTC),
            query=query,
        )
    )


def build_corpus(
    data_dir: Path,
    arxiv_client: ArxivClient,
    http: httpx.Client,
    target_size: int,
    pause: Callable[[float], None] = time.sleep,
    pause_seconds: float = 3.0,
) -> BuildReport:
    """Fetch seeds, then fill with topic searches until the corpus reaches target_size."""
    manifest_path = data_dir / "corpus_manifest.json"
    manifest = load_manifest(manifest_path, SNAPSHOT_VERSION)
    report = BuildReport()

    def handle(paper: Paper, query: str) -> None:
        # Concept: one bad paper must not stop the run. We record the failure and move
        # on, so a flaky network costs one paper and not the whole corpus (the plan's
        # "failed-document records instead of silent skips").
        try:
            _store_paper(paper, query, manifest, data_dir, http)
            report.downloaded += 1
            # Saving after every paper means a crash loses at most one paper of work.
            save_manifest(manifest, manifest_path)
        except Exception as exc:  # noqa: BLE001 - deliberate: record and continue
            log.error("paper_failed", key=paper.key, error=str(exc))
            report.failed.append(paper.key)
        # Be polite to arXiv between PDF requests (their terms: >= 3 s between hits).
        pause(pause_seconds)

    # ---- Step 1: seeds ----
    wanted = []
    for arxiv_id, topic, _note in SEEDS:
        if not _already_stored(manifest, data_dir, arxiv_id):
            wanted.append((arxiv_id, f"seed:{topic}"))
    if wanted:
        # One request for all missing seeds, instead of one request per paper.
        topic_of = {arxiv_id: q for arxiv_id, q in wanted}
        for paper in arxiv_client.fetch_by_ids([arxiv_id for arxiv_id, _ in wanted]):
            handle(paper, topic_of.get(paper.arxiv_id, "seed:unknown"))

    # ---- Step 2: fill the remaining slots with topic searches ----
    # Concept: only search while the corpus is short. Once it holds target_size papers
    # we never search again, so a later re-run cannot pull in different papers just
    # because arXiv's ranking changed.
    remaining = target_size - len(manifest.entries)
    if remaining > 0:
        per_topic = -(-remaining // len(TOPIC_QUERIES))  # ceiling division
        for topic, query in TOPIC_QUERIES:
            added = 0
            # Ask for extra results because many will be duplicates of papers we hold.
            for paper in arxiv_client.search(query, max_results=per_topic * 4):
                if added >= per_topic or len(manifest.entries) >= target_size:
                    break
                if any(e.arxiv_id == paper.arxiv_id for e in manifest.entries.values()):
                    continue
                handle(paper, f"search:{topic}")
                added += 1

    # Concept: derive, don't count by hand. Every paper in the manifest that this run
    # did not download was, by definition, already stored and intact. Computing it this
    # way covers seeds AND search-filled papers, and cannot drift out of sync with the
    # loops above the way separate counters could.
    report.skipped = len(manifest.entries) - report.downloaded
    log.info("build_done", summary=report.summary(), corpus_size=len(manifest.entries))
    return report
