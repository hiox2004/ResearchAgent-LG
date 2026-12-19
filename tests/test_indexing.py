"""Tests for index_chunks(): embed every chunk once, skip when already indexed.

Concept: these tests use an in-memory Qdrant client (QdrantClient(":memory:")) and a tiny
fake embedder defined here, so they run fast and need no model download and no server.
What they check is the orchestration: every chunk is indexed, batches are respected, a second
run skips embedding entirely, the collection name records the model and chunker, mixed
chunker versions are refused, and an empty corpus is a normal, empty result.
"""

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from research_agent.provenance.corpus_manifest import CorpusManifest, ManifestEntry
from research_agent.retrieval.indexing import index_chunks
from research_agent.retrieval.vector import VectorStore
from research_agent.schemas import Chunk

SNAPSHOT = "test-snapshot"
SHA = "c" * 64


class CountingEmbedder:
    """A fake Embedder that counts how often it is asked to embed.

    Concept: a counting fake. The second-run test asserts calls == 0, which proves the
    skip path never touches the model, not just that the counts happen to match.
    """

    name = "fakeembed"
    dim = 4

    def __init__(self) -> None:
        self.calls = 0  # how many times embed_passages() was called (one call per batch)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[float(len(text)), 1.0, 0.0, 0.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


def _write_paper(
    data_dir: Path, arxiv_id: str, chunker_version: str, n_chunks: int
) -> ManifestEntry:
    """Write one paper's chunk file in the same format build_chunks writes, and return its entry."""
    key = f"{arxiv_id}v1"
    chunks = [
        Chunk(
            chunk_id=f"{key}:{index}",
            doc_id=key,
            arxiv_id=arxiv_id,
            arxiv_version=1,
            chunk_index=index,
            page=1,
            section="Introduction",
            text=f"Paper {arxiv_id} passage {index} about dense retrieval.",
            content_hash=hashlib.sha256(f"{key}-{index}".encode()).hexdigest(),
            pdf_sha256=SHA,
            parser_version="parse-1",
            chunker_version=chunker_version,
        )
        for index in range(n_chunks)
    ]
    # Same layout as build_chunks: data_dir/chunks/<key>.jsonl, one JSON object per line.
    path = data_dir / "chunks" / f"{key}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(chunk.model_dump_json() + "\n" for chunk in chunks), encoding="utf-8")
    return ManifestEntry(
        arxiv_id=arxiv_id,
        arxiv_version=1,
        published=datetime(2020, 1, 1, tzinfo=UTC),
        pdf_sha256=SHA,
        pdf_path=f"pdfs/{key}.pdf",
        fetched_at=datetime(2026, 1, 1, tzinfo=UTC),
        query="seed:test",
    )


def _manifest(*entries: ManifestEntry) -> CorpusManifest:
    manifest = CorpusManifest(snapshot_version=SNAPSHOT)
    for entry in entries:
        manifest.add(entry)
    return manifest


def test_first_run_indexes_every_chunk(tmp_path: Path) -> None:
    entry_a = _write_paper(tmp_path, "2001.00001", "chunk-1", 3)
    entry_b = _write_paper(tmp_path, "2002.00002", "chunk-1", 3)
    client = QdrantClient(":memory:")
    embedder = CountingEmbedder()

    # batch_size=2 over 6 chunks means 3 batches, so the embedder is called 3 times.
    report = index_chunks(tmp_path, _manifest(entry_a, entry_b), embedder, client, batch_size=2)

    assert report.n_chunks == 6
    assert report.n_indexed == 6
    assert report.skipped is False
    assert embedder.calls == 3
    assert VectorStore(client, report.collection, embedder.dim).count() == 6


def test_second_run_skips_without_embedding(tmp_path: Path) -> None:
    entry = _write_paper(tmp_path, "2001.00001", "chunk-1", 4)
    manifest = _manifest(entry)
    client = QdrantClient(":memory:")

    first = CountingEmbedder()
    index_chunks(tmp_path, manifest, first, client)

    # Same client, same data: the collection already holds all 4 chunks.
    second = CountingEmbedder()
    report = index_chunks(tmp_path, manifest, second, client)

    assert report.skipped is True
    assert report.n_chunks == 4
    assert report.n_indexed == 0
    assert second.calls == 0  # the skip path never reaches the model


def test_collection_name_records_embedder_and_chunker(tmp_path: Path) -> None:
    entry = _write_paper(tmp_path, "2001.00001", "chunk-1", 2)
    embedder = CountingEmbedder()

    report = index_chunks(tmp_path, _manifest(entry), embedder, QdrantClient(":memory:"))

    assert embedder.name in report.collection
    assert "chunk-1" in report.collection


def test_two_chunker_versions_raise_value_error(tmp_path: Path) -> None:
    entry_a = _write_paper(tmp_path, "2001.00001", "chunk-1", 2)
    entry_b = _write_paper(tmp_path, "2002.00002", "chunk-2", 2)
    embedder = CountingEmbedder()

    with pytest.raises(ValueError, match="chunker_version"):
        index_chunks(tmp_path, _manifest(entry_a, entry_b), embedder, QdrantClient(":memory:"))
    # The check runs before any embedding, so a mixed corpus costs no model time.
    assert embedder.calls == 0


def test_empty_corpus_returns_zero_chunks(tmp_path: Path) -> None:
    embedder = CountingEmbedder()

    report = index_chunks(
        tmp_path, CorpusManifest(snapshot_version=SNAPSHOT), embedder, QdrantClient(":memory:")
    )

    assert report.n_chunks == 0
    assert report.n_indexed == 0
    assert report.skipped is False
    assert embedder.calls == 0
