"""Corpus manifest: the receipt of which exact PDFs are in the frozen eval corpus.

What: a JSON file (corpus_manifest.json) with one entry per paper edition in the
frozen eval corpus. Each entry records the arXiv id and version, the publication
date, the SHA-256 of the PDF bytes, where the PDF is stored and why it was
fetched. Why: ADR 001 says every metric must be tied to a named, unchanging
snapshot. This file is the proof of what that snapshot contains. How it fits: the
downloader calls CorpusManifest.add() for each PDF it stores, load_manifest() and
save_manifest() persist the file, and the eval code checks content_hash() to name
the snapshot it scored.
"""

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


# Concept: one row of the receipt. frozen=True makes it immutable, the same rule
# as Paper. Once a PDF is recorded, nothing may quietly edit its record. A new
# edition of a paper gets a new entry instead (see ADR 001).
class ManifestEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    arxiv_id: str  # without the version suffix, e.g. "2005.11401"
    arxiv_version: int  # 1, 2, 3, ...
    published: datetime  # date of version 1, copied from the Paper record
    # SHA-256 of the PDF bytes. This is the fingerprint: if the file on disk
    # changes by even one byte, the hash no longer matches.
    pdf_sha256: str
    # Relative to the data dir, with forward slashes, so the manifest reads the
    # same on Windows and Linux. Stored as text, not a Path, for that reason.
    pdf_path: str
    # When we downloaded the PDF, in UTC. This is a log of the fetch, not part of
    # the corpus identity, so content_hash() ignores it.
    fetched_at: datetime
    # Why the paper is here, e.g. "seed:rag" (a seed topic) or "search:reranking".
    query: str
    # What kind of source this is. The default keeps manifests written before this
    # field existed loadable, and content_hash() ignores it, so the snapshot's
    # identity is unchanged.
    source_type: str = "paper"

    @property
    def key(self) -> str:
        """Unique id for this exact edition, e.g. '2005.11401v4'."""
        # Same format as Paper.key, so a Paper and its manifest entry always agree
        # on the name of the edition.
        return f"{self.arxiv_id}v{self.arxiv_version}"


# Concept: the whole receipt. It holds a snapshot name (for example
# "eval-snapshot-v1") and a dict of entries keyed by edition key. A dict gives a
# fast has()/get() and makes a duplicate key a visible event in add().
class CorpusManifest(BaseModel):
    snapshot_version: str
    # default_factory gives each new manifest its own empty dict. A plain default
    # {} would be shared by every instance, which is a classic Python bug.
    entries: dict[str, ManifestEntry] = Field(default_factory=dict)

    def add(self, entry: ManifestEntry) -> None:
        """Insert an entry. Same key and same hash is a no-op; a different hash is an error."""
        existing = self.entries.get(entry.key)
        if existing is None:
            self.entries[entry.key] = entry
            return
        # Same key, same bytes: the PDF we already recorded is the one we fetched
        # again. Nothing to do, and keeping the first record is correct.
        if existing.pdf_sha256 == entry.pdf_sha256:
            return
        # Same key, different bytes: arXiv or our download changed under the
        # snapshot. Overwriting would hide that, and every metric built on the old
        # PDF would silently point at a different document. Refuse loudly instead.
        raise ValueError(
            f"{entry.key} is already in snapshot {self.snapshot_version!r} with a "
            f"different pdf_sha256 ({existing.pdf_sha256} vs {entry.pdf_sha256}). "
            "Create a new snapshot version rather than overwriting (ADR 001)."
        )

    def has(self, key: str) -> bool:
        return key in self.entries

    def get(self, key: str) -> ManifestEntry | None:
        # dict.get returns None for a missing key instead of raising KeyError, so
        # callers can write "if entry is None" without a try/except.
        return self.entries.get(key)

    def content_hash(self) -> str:
        """SHA-256 fingerprint of which PDFs the snapshot contains.

        Why only (key, pdf_sha256) pairs: the hash should answer "is this the same
        set of documents?", not "when did we fetch them?". If fetched_at were included,
        re-running the download would change the hash even though nothing in the
        corpus changed. Sorting the pairs makes the result independent of insertion
        order, and sort_keys/separators make the JSON text identical on every run.
        """
        pairs = sorted([key, entry.pdf_sha256] for key, entry in self.entries.items())
        # Concept: canonical JSON. Two dicts or lists with the same content must
        # produce the same bytes before hashing, or the hash is not reproducible.
        # sort_keys and the tight separators remove the formatting choices that
        # would otherwise differ.
        canonical = json.dumps(pairs, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_manifest(path: Path, snapshot_version: str) -> CorpusManifest:
    """Read the manifest from disk, or start an empty one if the file does not exist."""
    # A missing file is the normal state before the first download, so it is not
    # an error. An empty manifest with the right snapshot name is the starting point.
    if not path.exists():
        return CorpusManifest(snapshot_version=snapshot_version)

    raw = json.loads(path.read_text(encoding="utf-8"))
    # content_hash is derived data. We recompute it from the entries when needed,
    # so we drop the stored copy here. Passing it to pydantic would be rejected as
    # an unknown field.
    raw.pop("content_hash", None)

    manifest = CorpusManifest.model_validate(raw)
    # Concept: guard against mixing snapshots. The file names its own snapshot. If
    # the caller asks for a different one, the code is about to score the wrong
    # corpus, so stop instead of quietly loading it (ADR 001: a change of contents
    # needs a new snapshot version).
    if manifest.snapshot_version != snapshot_version:
        raise ValueError(
            f"{path} is snapshot {manifest.snapshot_version!r}, "
            f"but {snapshot_version!r} was requested."
        )
    return manifest


def save_manifest(manifest: CorpusManifest, path: Path) -> None:
    """Write the manifest atomically, with stable key order so git diffs stay small."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # model_dump(mode="json") turns datetimes into ISO text, which JSON can store.
    data = manifest.model_dump(mode="json")
    # The hash is stored in the file so a reader can check it without recomputing.
    # load_manifest() discards it, so it never feeds back into the data.
    data["content_hash"] = manifest.content_hash()

    # Concept: atomic write. Writing straight to the final path would leave a
    # half-written, corrupt file if the process crashed midway. Instead we write a
    # sibling .tmp file, then os.replace() it over the target. The replace is a
    # single step on the file system, so readers see either the old file or the new
    # one, never a partial one.
    tmp = path.with_suffix(".tmp")
    # sort_keys=True makes the key order fixed, so the same data always produces
    # the same bytes. indent=2 keeps the file readable and diff-friendly.
    tmp.write_text(
        json.dumps(data, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(tmp, path)
