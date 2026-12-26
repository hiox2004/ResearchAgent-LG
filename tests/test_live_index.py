"""Tests for index_live(): the live corpus is chunked and embedded apart from the frozen one.

Concept: these tests use a fake PDF reader (it returns fixed Blocks, so no real PDF is needed),
the real chunker, an in-memory Qdrant client and a counting fake embedder. They run fast and
need no model download, no network and no data/ folder. What they check: chunks are written
under data/live/chunks and never under the frozen data/chunks, the collection name starts with
"live__", a second run does nothing, and a missing or empty live manifest is a clear, empty
answer instead of an error.
"""

from datetime import UTC, datetime
from pathlib import Path

from qdrant_client import QdrantClient

from research_agent.live.feed import LIVE_SNAPSHOT_VERSION, live_dir, live_manifest_path
from research_agent.live.index import index_live
from research_agent.provenance.corpus_manifest import CorpusManifest, ManifestEntry, save_manifest
from research_agent.retrieval.vector import VectorStore
from research_agent.schemas import Block

SHA = "d" * 64


class CountingEmbedder:
    """A fake Embedder that counts how often it is asked to embed.

    Concept: a counting fake. The second-run test asserts calls == 0, which proves the skip
    path never reaches the model, not just that the counts happen to match.
    """

    name = "fakeembed"
    dim = 4

    def __init__(self) -> None:
        self.calls = 0  # one call per embedding batch

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[float(len(text)), 1.0, 0.0, 0.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


def fake_parse(pdf: Path) -> list[Block]:
    """Stand in for the PDF reader: one heading, then two body paragraphs on page 1.

    Concept: the parser is the only part replaced. The real chunker still cuts these blocks,
    so the chunk files and their fields are exactly what a real run would write.
    """
    return [
        Block(page=1, text="Introduction", font_size=14.0, is_heading=True),
        Block(
            page=1,
            text=f"Paragraph one of {pdf.stem} explains live retrieval in some detail.",
            font_size=10.0,
            is_heading=False,
        ),
        Block(
            page=1,
            text="Paragraph two adds a second sentence that gives the chunker more text to keep.",
            font_size=10.0,
            is_heading=False,
        ),
    ]


def _live_entry(arxiv_id: str) -> ManifestEntry:
    """One live manifest entry. pdf_path is relative to the LIVE folder, as feed.py writes it."""
    return ManifestEntry(
        arxiv_id=arxiv_id,
        arxiv_version=1,
        published=datetime(2026, 1, 1, tzinfo=UTC),
        pdf_sha256=SHA,
        pdf_path=f"pdfs/{arxiv_id}v1.pdf",
        fetched_at=datetime(2026, 1, 2, tzinfo=UTC),
        query="live:cs.CL",
    )


def _write_live_manifest(data_dir: Path, *entries: ManifestEntry) -> None:
    """Write data/live/corpus_manifest.json with the given papers, plus their fake PDF files."""
    manifest = CorpusManifest(snapshot_version=LIVE_SNAPSHOT_VERSION)
    for entry in entries:
        manifest.add(entry)
        pdf = live_dir(data_dir) / entry.pdf_path
        pdf.parent.mkdir(parents=True, exist_ok=True)
        pdf.write_bytes(b"%PDF-1.4 placeholder, the fake parser never opens it")
    save_manifest(manifest, live_manifest_path(data_dir))


def test_chunks_land_under_live_only(tmp_path: Path) -> None:
    _write_live_manifest(tmp_path, _live_entry("2601.00001"), _live_entry("2601.00002"))
    # A sentinel in the frozen chunks folder: it must survive the run byte for byte.
    frozen = tmp_path / "chunks"
    frozen.mkdir()
    sentinel = frozen / "2001.00001v1.jsonl"
    sentinel.write_text("frozen, do not touch\n", encoding="utf-8")

    report = index_live(tmp_path, CountingEmbedder(), QdrantClient(":memory:"), parse=fake_parse)

    # The live chunk files exist under data/live/chunks, one per paper.
    assert (live_dir(tmp_path) / "chunks" / "2601.00001v1.jsonl").exists()
    assert (live_dir(tmp_path) / "chunks" / "2601.00002v1.jsonl").exists()
    assert report.build.built == 2
    # The frozen folder holds only the sentinel, unchanged, and nothing new was written to it.
    assert sorted(p.name for p in frozen.iterdir()) == ["2001.00001v1.jsonl"]
    assert sentinel.read_text(encoding="utf-8") == "frozen, do not touch\n"


def test_collection_is_named_live_and_holds_every_chunk(tmp_path: Path) -> None:
    _write_live_manifest(tmp_path, _live_entry("2601.00001"))
    client = QdrantClient(":memory:")
    embedder = CountingEmbedder()

    report = index_live(tmp_path, embedder, client, parse=fake_parse)

    assert report.collection.startswith("live__")
    assert not report.collection.startswith("chunks__")
    assert report.index.n_chunks == report.build.total_chunks
    assert report.index.n_indexed == report.index.n_chunks
    assert VectorStore(client, report.collection, embedder.dim).count() == report.index.n_chunks


def test_second_run_is_a_no_op(tmp_path: Path) -> None:
    _write_live_manifest(tmp_path, _live_entry("2601.00001"), _live_entry("2601.00002"))
    client = QdrantClient(":memory:")
    index_live(tmp_path, CountingEmbedder(), client, parse=fake_parse)

    second = CountingEmbedder()
    report = index_live(tmp_path, second, client, parse=fake_parse)

    assert report.build.built == 0  # both papers' chunks were already up to date
    assert report.build.skipped == 2
    assert report.index.skipped is True  # the collection already held every chunk
    assert report.index.n_indexed == 0
    assert second.calls == 0  # the skip path never reaches the model


def test_missing_manifest_returns_empty_report(tmp_path: Path) -> None:
    client = QdrantClient(":memory:")

    report = index_live(tmp_path, CountingEmbedder(), client, parse=fake_parse)

    assert report.collection == ""
    assert report.build.built == 0
    assert report.index.n_chunks == 0
    assert "no live manifest" in report.summary()


def test_empty_manifest_returns_empty_report(tmp_path: Path) -> None:
    _write_live_manifest(tmp_path)  # a valid live manifest with zero papers

    report = index_live(tmp_path, CountingEmbedder(), QdrantClient(":memory:"), parse=fake_parse)

    assert report.collection == ""
    assert report.build.built == 0
    assert report.index.n_chunks == 0
    assert "no papers yet" in report.summary()
