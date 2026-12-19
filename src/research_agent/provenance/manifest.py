"""Run manifests: a record of where a result came from.

What: builds a small JSON file (manifest.json) describing one run, including the
git commit, the Python version, the platform and the settings used. Why: a result
on its own is not useful for research. You need to answer "what code and settings
produced this?", and to reproduce it later. How it fits: the pipeline calls
build_run_manifest() when a run starts or ends and write_manifest() to save it
next to the run's outputs.
"""

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from research_agent.config import ROOT


# Concept: a thin wrapper around the git command line. It runs git in the repo
# root and returns the printed output, or None when git cannot answer. Git is
# optional for this project (the code still runs without it), so a missing git is
# a normal case, not an error.
def _git(*args: str) -> str | None:
    try:
        # Concept: subprocess.run starts another program. capture_output=True
        # collects its printed text, text=True returns str instead of bytes, and
        # check=True raises CalledProcessError when git exits with an error code.
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
        # strip() removes the trailing newline that git always prints.
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        # CalledProcessError: this is not a git repo, or git returned an error.
        # FileNotFoundError: the git program is not installed on this machine.
        return None


def build_run_manifest(
    config: dict[str, Any], extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Everything needed to answer 'what exactly produced this result?'

    `extra` holds facts only the caller knows, such as the corpus hash and the gold-set
    version of an eval run. They are stored under their own key so they can never
    collide with the fields built here.
    """
    # Concept: reproducibility. A result can be recreated only if you know the
    # exact code, the settings and the environment that produced it. This function
    # records each of those facts so a result can be traced back later.
    status = _git("status", "--porcelain")
    return {
        # Timestamp in UTC so runs from any machine sort in the same order.
        "created_at": datetime.now(UTC).isoformat(),
        # The commit hash identifies the exact code version. Anyone with the
        # repository can check out this commit and run the same code again.
        "git_sha": _git("rev-parse", "HEAD"),
        # Concept: a dirty working tree. If there are uncommitted edits, the commit
        # hash does NOT describe the code that ran, because those edits are missing
        # from the commit. Recording this flag warns you that the run cannot be
        # reproduced from the commit alone. None means git was unavailable, so we
        # do not know. (An empty status means clean, so bool("") is False.)
        "git_dirty": bool(status) if status is not None else None,
        # sys.version looks like "3.12.4 (main, ...)". split()[0] keeps only the
        # version number.
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        # The settings the run used. The caller passes them in, so the manifest
        # records what was actually used, not what the defaults say.
        "config": config,
        # Concept: an eval score is only meaningful next to the data it was measured
        # on. Callers put the corpus hash and gold version here, so a metric can always
        # be traced to an exact corpus and an exact question set.
        "extra": extra or {},
    }


def write_manifest(manifest: dict[str, Any], dest_dir: Path) -> Path:
    # parents=True creates missing parent folders. exist_ok=True means it is not
    # an error if the folder already exists.
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / "manifest.json"
    # indent=2 makes the file readable by a person. default=str converts values
    # JSON cannot store, such as Path objects, into text instead of crashing.
    # Encoding is set to UTF-8 so the file reads the same on every OS.
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return path
