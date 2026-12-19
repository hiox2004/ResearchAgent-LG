"""Tests for research_agent.provenance.manifest.

What this checks: a run manifest can be written to disk as JSON and read back with
the same config and the expected fields (timestamp, Python version).
Why it matters: the manifest records "what exactly produced this result". If it
cannot be saved and loaded intact, reproducibility is lost.
"""

import json

from research_agent.provenance.manifest import build_run_manifest, write_manifest


def test_manifest_roundtrip(tmp_path):
    # tmp_path is a pytest fixture: a brand-new, empty folder just for this test.
    # Using it means the test never writes into the real project folders and
    # never sees files left behind by other tests.

    # Arrange + Act: build a manifest and write it into the temporary folder.
    manifest = build_run_manifest({"k": 5})
    path = write_manifest(manifest, tmp_path)

    # Act (round trip): read the file back from disk and parse the JSON.
    # A "roundtrip" test proves the data survives being saved and loaded.
    loaded = json.loads(path.read_text(encoding="utf-8"))

    # Assert: the config we passed in comes back unchanged, and the standard
    # fields are present.
    assert loaded["config"] == {"k": 5}
    assert "created_at" in loaded
    assert "python" in loaded


def test_extra_facts_are_recorded_separately():
    # `extra` carries eval-specific facts without touching the built-in fields.
    m = build_run_manifest({"k": 5}, extra={"corpus_hash": "abc", "gold_version": "gold-v1"})
    assert m["extra"] == {"corpus_hash": "abc", "gold_version": "gold-v1"}
    assert build_run_manifest({})["extra"] == {}
