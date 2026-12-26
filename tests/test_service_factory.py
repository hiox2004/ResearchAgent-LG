"""Tests for the service factory's live builder. No models, no Qdrant, no network.

What: `build_live_service()` must refuse, with a clear named error, to build when nothing has been
indexed for the live corpus. Why: without this check the live search would quietly return nothing
or fail deep inside the retriever with a confusing traceback. How: each test points
`settings.data_dir` at a temporary folder and writes (or omits) the live manifest. The check runs
before any embedder or Qdrant client is created, so these tests stay fast and offline.
"""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from research_agent.config import settings
from research_agent.live.feed import LIVE_SNAPSHOT_VERSION, live_dir, live_manifest_path
from research_agent.provenance.corpus_manifest import CorpusManifest, ManifestEntry, save_manifest
from research_agent.service.factory import LIVE_EMPTY_MESSAGE, LiveCorpusEmpty, build_live_service


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Concept: monkeypatch swaps the setting for the length of one test and restores it after,
    # so no test can leave a fake data folder behind for another test.
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    return tmp_path


def test_missing_live_manifest_raises_live_corpus_empty(data_dir: Path) -> None:
    assert not live_manifest_path(data_dir).exists()
    with pytest.raises(LiveCorpusEmpty) as info:
        build_live_service()
    assert str(info.value) == (
        "No live papers indexed: run scripts/update_live.py then scripts/index_live.py"
    )
    assert str(info.value) == LIVE_EMPTY_MESSAGE


def test_live_manifest_with_no_entries_raises_live_corpus_empty(data_dir: Path) -> None:
    save_manifest(
        CorpusManifest(snapshot_version=LIVE_SNAPSHOT_VERSION), live_manifest_path(data_dir)
    )
    with pytest.raises(LiveCorpusEmpty):
        build_live_service()


def test_live_manifest_entries_without_chunk_files_raises_live_corpus_empty(data_dir: Path) -> None:
    # Concept: a manifest that lists papers is not enough. The index needs their chunk files too,
    # so papers that were downloaded but never chunked still count as "nothing indexed".
    entry = ManifestEntry(
        arxiv_id="2401.00001",
        arxiv_version=1,
        published=datetime(2024, 1, 1, tzinfo=UTC),
        pdf_sha256="a" * 64,
        pdf_path="pdfs/2401.00001v1.pdf",
        fetched_at=datetime(2024, 1, 2, tzinfo=UTC),
        query="live:cs.CL",
    )
    manifest = CorpusManifest(snapshot_version=LIVE_SNAPSHOT_VERSION)
    manifest.add(entry)
    save_manifest(manifest, live_manifest_path(data_dir))
    assert not (live_dir(data_dir) / "chunks").exists()
    with pytest.raises(LiveCorpusEmpty):
        build_live_service()


def test_build_service_is_still_importable() -> None:
    # Concept: the frozen builder keeps its name and location, so existing callers
    # (the API default, the MCP default, the scripts) keep working unchanged.
    from research_agent.service.factory import build_service

    assert callable(build_service)
