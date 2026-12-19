"""Build (or resume) the chunk files for every paper in the frozen corpus.

What: for each PDF in the corpus manifest, parse it into Blocks, split those Blocks
into Chunks, and store the Chunks as one JSON Lines file per paper. Why: the parser
and the chunker are the two steps most likely to be improved later. If their output
is stored on disk, retrieval and evaluation can read chunks without re-parsing every
PDF, and a change to either step is visible as a change in a file. How it fits:
scripts/build_chunks.py is a thin command-line wrapper around build_all_chunks().
It reads the manifest that build_corpus() wrote, so the chunks always come from the
exact PDF bytes that the manifest names.
"""

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from research_agent.ingestion.chunking import CHUNKER_VERSION, chunk_blocks
from research_agent.ingestion.parse import PARSER_VERSION, parse_pdf
from research_agent.observability.logs import get_logger
from research_agent.provenance.corpus_manifest import CorpusManifest, ManifestEntry
from research_agent.schemas import Block, Chunk

log = get_logger(__name__)


# Concept: a result object, the same idea as BuildReport in build_corpus.py. Counts and
# failure messages are returned, not only printed, so the caller and the tests can
# check exactly what happened in the run.
@dataclass
class BuildReport:
    built: int = 0
    skipped: int = 0
    failed: list[str] = field(default_factory=list)
    total_chunks: int = 0  # chunks in every paper that is now on disk (built or skipped)

    def summary(self) -> str:
        return (
            f"{self.built} built, {self.skipped} skipped, {len(self.failed)} failed, "
            f"{self.total_chunks} chunks total"
        )


def _chunks_dir(data_dir: Path) -> Path:
    return data_dir / "chunks"


def _read_meta(meta_path: Path) -> dict[str, object] | None:
    """Return the saved meta record, or None if it is missing or unreadable."""
    # Concept: treat a broken file as "not built yet" instead of crashing. A meta file
    # cut short by a crash must cost one rebuild, not stop the whole run.
    if not meta_path.exists():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _is_up_to_date(data_dir: Path, entry: ManifestEntry) -> bool:
    """True if the stored chunks were made from this PDF by the current code."""
    # Concept: idempotency. The chunks are a function of three inputs: the PDF bytes,
    # the parser version and the chunker version. If all three still match what is on
    # disk, rebuilding would produce the same answer, so we skip. If any one changed,
    # the stored chunks are stale and must be rebuilt.
    key = entry.key
    chunks_dir = _chunks_dir(data_dir)
    meta = _read_meta(chunks_dir / f"{key}.meta.json")
    if meta is None or not (chunks_dir / f"{key}.jsonl").exists():
        return False
    return (
        meta.get("pdf_sha256") == entry.pdf_sha256
        and meta.get("parser_version") == PARSER_VERSION
        and meta.get("chunker_version") == CHUNKER_VERSION
    )


def _write_atomic(path: Path, text: str) -> None:
    """Write text to path so readers see either the old file or the new one, never half."""
    # Concept: atomic write. We write a sibling .tmp file first and then os.replace() it
    # over the target. The replace is one step on the file system, so a crash in the
    # middle leaves the old file intact instead of a corrupt, half-written one.
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _store_chunks(
    data_dir: Path,
    entry: ManifestEntry,
    chunks: list[Chunk],
) -> None:
    """Write the JSONL file and then the meta file for one paper."""
    key = entry.key
    chunks_dir = _chunks_dir(data_dir)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    # Concept: JSON Lines. One JSON object per line lets a reader stream the file, and
    # a diff shows exactly which chunks changed. model_dump_json gives each Chunk as
    # a compact, valid JSON object.
    body = "".join(chunk.model_dump_json() + "\n" for chunk in chunks)
    _write_atomic(chunks_dir / f"{key}.jsonl", body)

    # Concept: write order. The chunks file goes first and the meta file second. The
    # meta file is the "done" marker that _is_up_to_date() looks at. If we crashed
    # after writing meta but before the chunks, the next run would wrongly skip a
    # paper whose file is stale. Writing meta last means a crash only causes a rebuild.
    meta = {
        "pdf_sha256": entry.pdf_sha256,
        "parser_version": PARSER_VERSION,
        "chunker_version": CHUNKER_VERSION,
        "n_chunks": len(chunks),
    }
    _write_atomic(
        chunks_dir / f"{key}.meta.json",
        json.dumps(meta, indent=2, sort_keys=True),
    )


def build_all_chunks(
    data_dir: Path,
    manifest: CorpusManifest,
    parse: Callable[[Path], list[Block]] = parse_pdf,
    chunk: Callable[..., list[Chunk]] = chunk_blocks,
) -> BuildReport:
    """Parse and chunk every paper in the manifest, skipping the ones already up to date.

    parse and chunk are parameters so tests can pass fake functions. In normal use the
    defaults are the real parser and chunker from this package.
    """
    report = BuildReport()

    # Concept: sorted keys. Papers are processed in a fixed order, so two runs produce
    # the same log lines and the same report, and nothing depends on dict insertion order.
    for key in sorted(manifest.entries):
        entry = manifest.entries[key]
        pdf = data_dir / entry.pdf_path
        out_path = _chunks_dir(data_dir) / f"{key}.jsonl"

        # ---- Skip path: the stored chunks already match this PDF and this code ----
        if _is_up_to_date(data_dir, entry):
            report.skipped += 1
            # Read the count from the meta file so the total covers skipped papers too.
            meta = _read_meta(_chunks_dir(data_dir) / f"{key}.meta.json") or {}
            # Concept: the meta file is JSON, so its values arrive as "object". Checking
            # the type before using the value keeps the type checker and the data honest.
            n_chunks = meta.get("n_chunks")
            if isinstance(n_chunks, int):
                report.total_chunks += n_chunks
            continue

        # Concept: one bad paper must not stop the run. We record the failure and move on,
        # the same rule build_corpus() uses. A broken PDF costs one paper, not the corpus.
        try:
            blocks = parse(pdf)
            chunks = chunk(
                blocks,
                arxiv_id=entry.arxiv_id,
                arxiv_version=entry.arxiv_version,
                pdf_sha256=entry.pdf_sha256,
                source_type=entry.source_type,
                parser_version=PARSER_VERSION,
            )
        except Exception as exc:  # noqa: BLE001 - deliberate: record and continue
            log.error("chunking_failed", key=key, error=str(exc))
            report.failed.append(f"{key}: {exc}")
            continue

        # Concept: a paper with no chunks is a failure, not a success. If we stored an
        # empty file with n_chunks=0, the next run would skip it and the problem would
        # stay hidden. Writing nothing means the paper is retried next time.
        if not chunks:
            log.error("chunking_failed", key=key, error="no chunks")
            report.failed.append(f"{key}: no chunks")
            continue

        _store_chunks(data_dir, entry, chunks)
        report.built += 1
        report.total_chunks += len(chunks)
        log.info("chunks_built", key=key, n_chunks=len(chunks), out=str(out_path))

    log.info("build_chunks_done", summary=report.summary())
    return report


def load_chunks(data_dir: Path, key: str) -> list[Chunk]:
    """Read one paper's chunks back from its JSON Lines file, in stored order."""
    path = _chunks_dir(data_dir) / f"{key}.jsonl"
    # Concept: validation on the way in. model_validate_json checks every field of every
    # line against the Chunk model, so a hand-edited or damaged file fails loudly here.
    return [
        Chunk.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
