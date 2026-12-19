"""Tests for the corpus manifest (the frozen eval corpus receipt).

What: checks that the manifest saves and loads without losing data, refuses to
overwrite a PDF with different bytes, and fingerprints only the document set.
Why: the manifest is the evidence behind every eval number (ADR 001), so a bug
here would quietly corrupt the proof. How: pytest runs each test against a fresh
temporary folder (tmp_path), so no test touches the real data dir or the network.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from research_agent.provenance.corpus_manifest import (
    CorpusManifest,
    ManifestEntry,
    load_manifest,
    save_manifest,
)

SNAPSHOT = "eval-snapshot-v1"
HASH_A = "a" * 64
HASH_B = "b" * 64


# Concept: a helper factory. Each test needs a ManifestEntry, and most of its
# fields are noise for that test. Defaults keep each test short and make the one
# field that matters stand out in the test body.
def make_entry(
    arxiv_id: str = "2005.11401",
    arxiv_version: int = 4,
    pdf_sha256: str = HASH_A,
    fetched_at: datetime | None = None,
    query: str = "seed:rag",
) -> ManifestEntry:
    return ManifestEntry(
        arxiv_id=arxiv_id,
        arxiv_version=arxiv_version,
        published=datetime(2020, 5, 22, tzinfo=UTC),
        pdf_sha256=pdf_sha256,
        pdf_path=f"pdfs/{arxiv_id}v{arxiv_version}.pdf",
        fetched_at=fetched_at or datetime(2026, 12, 19, 10, 0, tzinfo=UTC),
        query=query,
    )


def test_round_trip_save_then_load(tmp_path: Path) -> None:
    path = tmp_path / "corpus_manifest.json"
    manifest = CorpusManifest(snapshot_version=SNAPSHOT)
    manifest.add(make_entry())
    manifest.add(make_entry(arxiv_id="2312.10997", arxiv_version=2, pdf_sha256=HASH_B))

    save_manifest(manifest, path)
    loaded = load_manifest(path, SNAPSHOT)

    # Equality on pydantic models compares every field, so this proves nothing was
    # lost or changed by the JSON trip (datetimes included).
    assert loaded == manifest
    assert loaded.has("2005.11401v4")
    assert loaded.get("2312.10997v2") == manifest.get("2312.10997v2")


def test_saved_file_contains_content_hash(tmp_path: Path) -> None:
    path = tmp_path / "corpus_manifest.json"
    manifest = CorpusManifest(snapshot_version=SNAPSHOT)
    manifest.add(make_entry())

    save_manifest(manifest, path)

    # The stored hash must match the one computed in memory, so a reader of the
    # file can trust it without loading the whole manifest.
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["content_hash"] == manifest.content_hash()


def test_load_missing_file_returns_empty_manifest(tmp_path: Path) -> None:
    path = tmp_path / "does_not_exist.json"

    manifest = load_manifest(path, SNAPSHOT)

    # A missing file is the normal state before the first download, so we get an
    # empty manifest with the snapshot name set, not an exception.
    assert manifest.snapshot_version == SNAPSHOT
    assert manifest.entries == {}


def test_load_refuses_a_different_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "corpus_manifest.json"
    save_manifest(CorpusManifest(snapshot_version=SNAPSHOT), path)

    # Mixing snapshots would score the eval against the wrong corpus (ADR 001).
    with pytest.raises(ValueError, match="eval-snapshot-v2"):
        load_manifest(path, "eval-snapshot-v2")


def test_add_same_key_same_hash_is_noop() -> None:
    manifest = CorpusManifest(snapshot_version=SNAPSHOT)
    first = make_entry(fetched_at=datetime(2026, 12, 19, 10, 0, tzinfo=UTC))
    again = make_entry(fetched_at=datetime(2026, 12, 20, 9, 0, tzinfo=UTC))

    manifest.add(first)
    manifest.add(again)

    # Still one entry, and it is the original record, not the re-fetch.
    assert len(manifest.entries) == 1
    assert manifest.get("2005.11401v4") == first


def test_add_same_key_different_hash_raises() -> None:
    manifest = CorpusManifest(snapshot_version=SNAPSHOT)
    original = make_entry(pdf_sha256=HASH_A)
    manifest.add(original)

    # Same arXiv edition, different bytes: this must fail loudly, never overwrite.
    with pytest.raises(ValueError, match="different pdf_sha256"):
        manifest.add(make_entry(pdf_sha256=HASH_B))

    assert manifest.get("2005.11401v4") == original


def test_content_hash_ignores_fetched_at() -> None:
    early = CorpusManifest(snapshot_version=SNAPSHOT)
    early.add(make_entry(fetched_at=datetime(2026, 12, 19, 10, 0, tzinfo=UTC)))

    late = CorpusManifest(snapshot_version=SNAPSHOT)
    late.add(make_entry(fetched_at=datetime(2027, 1, 5, 8, 30, tzinfo=UTC)))

    # Re-running the download must not change the corpus identity, so the hash
    # must not depend on when the PDFs were fetched.
    assert early.content_hash() == late.content_hash()


def test_content_hash_changes_when_a_pdf_hash_changes() -> None:
    before = CorpusManifest(snapshot_version=SNAPSHOT)
    before.add(make_entry(pdf_sha256=HASH_A))

    after = CorpusManifest(snapshot_version=SNAPSHOT)
    after.add(make_entry(pdf_sha256=HASH_B))

    # A different PDF is a different corpus, so the fingerprint must change.
    assert before.content_hash() != after.content_hash()


def test_content_hash_is_independent_of_insertion_order() -> None:
    forward = CorpusManifest(snapshot_version=SNAPSHOT)
    forward.add(make_entry())
    forward.add(make_entry(arxiv_id="2312.10997", arxiv_version=2, pdf_sha256=HASH_B))

    backward = CorpusManifest(snapshot_version=SNAPSHOT)
    backward.add(make_entry(arxiv_id="2312.10997", arxiv_version=2, pdf_sha256=HASH_B))
    backward.add(make_entry())

    # The sorted pairs make the hash the same no matter the order papers were added.
    assert forward.content_hash() == backward.content_hash()


def test_save_is_atomic_and_leaves_no_tmp_file(tmp_path: Path) -> None:
    path = tmp_path / "corpus_manifest.json"
    manifest = CorpusManifest(snapshot_version=SNAPSHOT)
    manifest.add(make_entry())

    save_manifest(manifest, path)
    # Saving again over an existing file must also work, and still leave no
    # temporary file behind.
    manifest.add(make_entry(arxiv_id="2312.10997", arxiv_version=2, pdf_sha256=HASH_B))
    save_manifest(manifest, path)

    assert path.exists()
    # The temporary file is renamed onto the final path by os.replace, so it must
    # be gone. If it were still here, a crash mid-save could leave a stale copy.
    assert not path.with_suffix(".tmp").exists()
    assert load_manifest(path, SNAPSHOT) == manifest


def test_manifest_written_before_source_type_still_loads(tmp_path):
    # The committed manifest has no source_type; it must load with the default and
    # keep the same content_hash.
    import json

    from research_agent.provenance.corpus_manifest import load_manifest

    legacy = {
        "snapshot_version": "s",
        "entries": {
            "1.1v1": {
                "arxiv_id": "1.1",
                "arxiv_version": 1,
                "published": "2020-01-01T00:00:00Z",
                "pdf_sha256": "h",
                "pdf_path": "pdfs/1.1v1.pdf",
                "fetched_at": "2020-01-02T00:00:00Z",
                "query": "seed:rag",
            }
        },
    }
    path = tmp_path / "m.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    assert load_manifest(path, "s").entries["1.1v1"].source_type == "paper"
