"""Tests for build_all_chunks() and load_chunks().

Concept: these tests use fake parse and chunk functions passed in as parameters, and
tiny dummy files instead of real PDFs. That keeps them fast and independent of the real
parser and chunker. What they check is the orchestration rules: idempotency, rebuilds
when an input changes, failures recorded without stopping the run, and a faithful
round trip through the JSON Lines files.
"""

import hashlib
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from research_agent.ingestion.build_chunks import build_all_chunks, load_chunks
from research_agent.ingestion.parse import PARSER_VERSION
from research_agent.provenance.corpus_manifest import CorpusManifest, ManifestEntry
from research_agent.schemas import Block, Chunk

# Two papers with different ids, so their sorted keys are predictable.
PAPER_A = "2001.00001"
PAPER_B = "2002.00002"
SHA_A = "a" * 64
SHA_B = "b" * 64


def _entry(arxiv_id: str, sha: str) -> ManifestEntry:
    return ManifestEntry(
        arxiv_id=arxiv_id,
        arxiv_version=1,
        published=datetime(2020, 1, 1, tzinfo=UTC),
        pdf_sha256=sha,
        pdf_path=f"pdfs/{arxiv_id}v1.pdf",
        fetched_at=datetime(2026, 1, 1, tzinfo=UTC),
        query="seed:test",
    )


def _manifest(sha_a: str = SHA_A, sha_b: str = SHA_B) -> CorpusManifest:
    manifest = CorpusManifest(snapshot_version="test-snapshot")
    manifest.add(_entry(PAPER_A, sha_a))
    manifest.add(_entry(PAPER_B, sha_b))
    return manifest


def _make_pdfs(data_dir: Path) -> None:
    # The fake parser ignores the bytes, but real files keep the layout honest.
    (data_dir / "pdfs").mkdir(parents=True, exist_ok=True)
    for arxiv_id in (PAPER_A, PAPER_B):
        (data_dir / "pdfs" / f"{arxiv_id}v1.pdf").write_bytes(b"%PDF-fake")


def fake_parse(pdf_path: Path) -> list[Block]:
    """Return two blocks, or raise for a file whose name contains 'broken'."""
    if "broken" in pdf_path.name:
        raise ValueError("cannot read this PDF")
    return [
        Block(page=1, text="Introduction text.", font_size=10.0, is_heading=False),
        Block(page=2, text="Method text.", font_size=10.0, is_heading=False),
    ]


def make_fake_chunk(empty_for: set[str] | None = None) -> Callable[..., list[Chunk]]:
    """Build a fake chunker. It returns one chunk per block, or none for 'empty_for' ids."""
    empty_for = empty_for or set()

    def fake_chunk(
        blocks: list[Block],
        *,
        arxiv_id: str,
        arxiv_version: int,
        pdf_sha256: str,
        source_type: str = "paper",
        parser_version: str = "parse-1",
        **_ignored: object,
    ) -> list[Chunk]:
        if arxiv_id in empty_for:
            return []
        doc_id = f"{arxiv_id}v{arxiv_version}"
        return [
            Chunk(
                chunk_id=f"{doc_id}:{i}",
                doc_id=doc_id,
                arxiv_id=arxiv_id,
                arxiv_version=arxiv_version,
                chunk_index=i,
                page=block.page,
                section="Front matter",
                text=block.text,
                content_hash=hashlib.sha256(block.text.encode("utf-8")).hexdigest(),
                pdf_sha256=pdf_sha256,
                parser_version=parser_version,
                chunker_version="chunk-test",
                source_type=source_type,
            )
            for i, block in enumerate(blocks)
        ]

    return fake_chunk


def test_first_run_builds_both_papers_and_writes_files(tmp_path: Path) -> None:
    _make_pdfs(tmp_path)
    report = build_all_chunks(tmp_path, _manifest(), fake_parse, make_fake_chunk())

    assert report.built == 2
    assert report.skipped == 0
    assert report.failed == []
    assert report.total_chunks == 4  # two papers, two chunks each
    for arxiv_id in (PAPER_A, PAPER_B):
        key = f"{arxiv_id}v1"
        assert (tmp_path / "chunks" / f"{key}.jsonl").exists()
        assert (tmp_path / "chunks" / f"{key}.meta.json").exists()


def test_second_run_skips_both_and_leaves_files_byte_identical(tmp_path: Path) -> None:
    _make_pdfs(tmp_path)
    build_all_chunks(tmp_path, _manifest(), fake_parse, make_fake_chunk())
    chunks_dir = tmp_path / "chunks"
    before = {p.name: p.read_bytes() for p in chunks_dir.iterdir()}

    # A parser that fails if it is called proves that the skip really skips the work.
    def must_not_parse(pdf_path: Path) -> list[Block]:
        raise AssertionError("parse should not run on the second pass")

    report = build_all_chunks(tmp_path, _manifest(), must_not_parse, make_fake_chunk())

    assert report.built == 0
    assert report.skipped == 2
    assert report.failed == []
    assert report.total_chunks == 4  # skipped papers still count toward the total
    after = {p.name: p.read_bytes() for p in chunks_dir.iterdir()}
    assert after == before


def test_changed_pdf_sha256_triggers_rebuild(tmp_path: Path) -> None:
    _make_pdfs(tmp_path)
    build_all_chunks(tmp_path, _manifest(), fake_parse, make_fake_chunk())

    # Same paper, new bytes: the manifest now names a different sha256 for paper A.
    new_sha = "c" * 64
    report = build_all_chunks(tmp_path, _manifest(sha_a=new_sha), fake_parse, make_fake_chunk())

    assert report.built == 1  # only paper A is rebuilt
    assert report.skipped == 1
    meta = (tmp_path / "chunks" / f"{PAPER_A}v1.meta.json").read_text(encoding="utf-8")
    assert new_sha in meta


def test_parse_failure_is_recorded_and_other_paper_still_builds(tmp_path: Path) -> None:
    _make_pdfs(tmp_path)
    # Rename paper A's PDF so the fake parser raises for it.
    (tmp_path / "pdfs" / f"{PAPER_A}v1.pdf").rename(tmp_path / "pdfs" / "broken.pdf")
    manifest = CorpusManifest(snapshot_version="test-snapshot")
    manifest.add(
        ManifestEntry(
            arxiv_id=PAPER_A,
            arxiv_version=1,
            published=datetime(2020, 1, 1, tzinfo=UTC),
            pdf_sha256=SHA_A,
            pdf_path="pdfs/broken.pdf",
            fetched_at=datetime(2026, 1, 1, tzinfo=UTC),
            query="seed:test",
        )
    )
    manifest.add(_entry(PAPER_B, SHA_B))

    report = build_all_chunks(tmp_path, manifest, fake_parse, make_fake_chunk())

    assert report.built == 1
    assert len(report.failed) == 1
    assert report.failed[0].startswith(f"{PAPER_A}v1:")
    assert "cannot read this PDF" in report.failed[0]
    assert (tmp_path / "chunks" / f"{PAPER_B}v1.jsonl").exists()
    # The failed paper wrote nothing, so the next run will retry it.
    assert not (tmp_path / "chunks" / f"{PAPER_A}v1.meta.json").exists()


def test_zero_chunks_is_recorded_as_failed(tmp_path: Path) -> None:
    _make_pdfs(tmp_path)
    report = build_all_chunks(
        tmp_path,
        _manifest(),
        fake_parse,
        make_fake_chunk(empty_for={PAPER_A}),
    )

    assert report.built == 1
    assert report.failed == [f"{PAPER_A}v1: no chunks"]
    assert not (tmp_path / "chunks" / f"{PAPER_A}v1.jsonl").exists()


def test_load_chunks_round_trips_equal_chunks(tmp_path: Path) -> None:
    _make_pdfs(tmp_path)
    build_all_chunks(tmp_path, _manifest(), fake_parse, make_fake_chunk())

    loaded = load_chunks(tmp_path, f"{PAPER_B}v1")
    expected = make_fake_chunk()(
        fake_parse(tmp_path / "pdfs" / f"{PAPER_B}v1.pdf"),
        arxiv_id=PAPER_B,
        arxiv_version=1,
        pdf_sha256=SHA_B,
        parser_version=PARSER_VERSION,
    )

    assert loaded == expected
    assert [c.chunk_index for c in loaded] == [0, 1]
