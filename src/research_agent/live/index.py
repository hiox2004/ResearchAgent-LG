"""Index the live corpus: chunk the live papers, then embed them into their own collection.

What: `index_live` reads the live manifest (data/live/corpus_manifest.json), cuts every live
PDF into chunks under data/live/chunks, and embeds those chunks into a Qdrant collection whose
name starts with "live__". Why: the frozen eval corpus must never change (ADR 001), but a
search over last week's papers still needs vectors. Running the same two steps the frozen
corpus uses, on a separate folder and into a separate collection, gives live search without
touching a single frozen file. How it fits: live/feed.py adds papers to the live manifest;
this module turns them into searchable vectors; scripts/index_live.py is the thin command-line
wrapper. Every network and model dependency is injected (the embedder and the client), so
tests run with fakes and never download anything.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient

from research_agent.ingestion.build_chunks import BuildReport, build_all_chunks
from research_agent.ingestion.parse import parse_pdf
from research_agent.live.feed import LIVE_SNAPSHOT_VERSION, live_dir, live_manifest_path
from research_agent.models.base import Embedder
from research_agent.observability.logs import get_logger
from research_agent.provenance.corpus_manifest import CorpusManifest, load_manifest
from research_agent.retrieval.indexing import IndexReport, index_chunks
from research_agent.retrieval.vector import live_collection_name
from research_agent.schemas import Block

log = get_logger(__name__)


# Concept: a result object, the same pattern as BuildReport and IndexReport. It holds the
# two step reports plus the collection name, so a caller (and a test) can read every count
# without parsing printed text. The message explains an empty run in plain words.
@dataclass
class LiveIndexReport:
    build: BuildReport
    index: IndexReport
    collection: str = ""  # the live collection name; empty when there was nothing to index
    message: str = ""  # why the run did nothing, when it did nothing; empty otherwise

    def summary(self) -> str:
        if self.message:
            return self.message
        return f"{self.build.summary()} | {self.index.summary()}"


def _empty_report(message: str) -> LiveIndexReport:
    """A report for a run with nothing to do. It is a normal answer, not an error."""
    return LiveIndexReport(build=BuildReport(), index=IndexReport(), message=message)


def index_live(
    data_dir: Path,
    embedder: Embedder,
    client: QdrantClient,
    # Concept: the PDF reader is a parameter. The real parse_pdf is the default; a test can pass
    # a small fake so it needs no real PDF and no PDF library.
    parse: Callable[[Path], list[Block]] = parse_pdf,
) -> LiveIndexReport:
    """Chunk and embed every live paper. Safe to re-run: a second run builds and embeds nothing."""
    # Concept: the live manifest is the only list of live papers. We check that it exists
    # before loading, because load_manifest() quietly returns an EMPTY manifest for a missing
    # file. A missing file here would then look like "zero papers" with no explanation, so we
    # say so explicitly instead.
    path = live_manifest_path(data_dir)
    if not path.exists():
        log.info("live_index_no_manifest", path=str(path))
        return _empty_report(f"no live manifest at {path}: run scripts/update_live.py first")

    manifest: CorpusManifest = load_manifest(path, LIVE_SNAPSHOT_VERSION)
    if not manifest.entries:
        log.info("live_index_empty_manifest", path=str(path))
        return _empty_report(f"the live manifest at {path} has no papers yet: nothing to index")

    # Concept: the folder decides where files land. We pass live_dir(data_dir) as the data dir,
    # so build_all_chunks writes data/live/chunks and reads PDFs from data/live/<pdf_path>.
    # The frozen data/chunks folder is never named here, so it cannot be written by accident.
    root = live_dir(data_dir)
    build = build_all_chunks(root, manifest, parse=parse)

    # Concept: the same index step as the frozen corpus, with one difference: the injected
    # name_fn gives the live collection its own "live__" name. Vectors from live papers and
    # vectors from the frozen corpus therefore never share a collection, and an eval run can
    # never pick up a live paper by mistake.
    index = index_chunks(root, manifest, embedder, client, name_fn=live_collection_name)

    log.info("live_index_done", collection=index.collection, indexed=index.n_indexed)
    return LiveIndexReport(build=build, index=index, collection=index.collection)
