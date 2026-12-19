"""Tests for research_agent.config.

What this checks: a relative DATA_DIR setting is resolved against the repository
root, not against whatever folder the user happens to run the program from.
Why it matters: the same program must find the same data folder from any working
directory, or results and manifests end up scattered across random places.
"""

from pathlib import Path

from research_agent.config import ROOT, Settings


def test_relative_data_dir_resolves_to_repo_root():
    # Arrange + Act: build a Settings object with a relative path ("data").
    # Settings is a pydantic model; its validator turns relative paths into absolute ones.
    # Assert: the result is ROOT / "data", i.e. anchored at the repo root.
    assert Settings(data_dir=Path("data")).data_dir == ROOT / "data"
