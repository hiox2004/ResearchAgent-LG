"""Weekly digest: list what the live corpus gained recently, as plain data.

What: `weekly_digest` picks the live-manifest entries that were published or fetched
since a date, optionally keeps only those whose title or query mentions a topic word,
and returns them as a list of plain dicts. Why: a person (or a later agent step) wants a
short "what is new" list without opening the manifest by hand. Plain dicts are easy to
print, test and serialise. How it fits: it reads the live manifest and the metadata
files written by feed.py. It calls no LLM and makes no network request.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from research_agent.provenance.corpus_manifest import CorpusManifest


def weekly_digest(
    manifest: CorpusManifest,
    since: datetime,
    topic: str | None = None,
    metadata_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Return live entries published or fetched since `since`, newest first, as plain dicts.

    Each dict has: arxiv_id, version, published (ISO text), url, and title. The title is
    read from the stored metadata file when metadata_dir is given and the file exists,
    otherwise it is ''.
    """
    since_utc = _as_utc(since)
    needle = topic.lower() if topic else None

    picked: list[tuple[datetime, dict[str, Any]]] = []
    for entry in manifest.entries.values():
        # Concept: "published or fetched since". An entry is included if either date is recent.
        # published is the paper's own date, and fetched_at is when we stored it.
        if _as_utc(entry.published) < since_utc and _as_utc(entry.fetched_at) < since_utc:
            continue
        title = _read_title(metadata_dir, entry.key) if metadata_dir is not None else ""
        # Concept: topic filter. A keyword matches if it appears in the title or in the query
        # that found the paper. The match is case-insensitive.
        if needle is not None and needle not in title.lower() and needle not in entry.query.lower():
            continue
        row = {
            "arxiv_id": entry.arxiv_id,
            "version": entry.arxiv_version,
            "published": entry.published.isoformat(),
            "url": f"https://arxiv.org/abs/{entry.key}",
            "title": title,
        }
        picked.append((_as_utc(entry.published), row))

    # Concept: newest first, with the arXiv id as a tie-breaker, so the output order is
    # deterministic. The sort key is kept apart from the rows, so the rows stay plain data.
    picked.sort(key=lambda pair: (pair[0], pair[1]["arxiv_id"]), reverse=True)
    return [row for _, row in picked]


def _read_title(metadata_dir: Path | None, key: str) -> str:
    """The title from the stored metadata file, or '' if there is no file or no title."""
    if metadata_dir is None:
        return ""
    path = metadata_dir / f"{key}.json"
    if not path.is_file():
        return ""
    # Concept: we read the JSON as plain data instead of building a Paper, so one missing or
    # extra field in an old metadata file cannot break the digest.
    data = json.loads(path.read_text(encoding="utf-8"))
    title = data.get("title", "")
    return title if isinstance(title, str) else ""


def _as_utc(moment: datetime) -> datetime:
    """Treat a naive datetime as UTC, so it can be compared with the timezone-aware stored dates."""
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment
