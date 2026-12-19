"""PDF downloader: fetch one paper's PDF and store it safely on disk.

What: downloads the PDF for one `Paper`, checks that it really is a PDF, saves it
under a name that includes the version, and returns the file's SHA-256 fingerprint.
Why: arXiv sometimes answers with an HTML error page and a 200 status, and a
half-written file looks just like a finished one. This module guards against both,
and the fingerprint lets a later run tell whether a file is still the one we saved.
How it fits: the ingestion step calls make_client() once, then download_pdf() for
each paper, and is_up_to_date() to skip papers that are already stored correctly.
"""

import hashlib
import os
from pathlib import Path

import httpx

from research_agent.observability.logs import get_logger
from research_agent.schemas import Paper

log = get_logger(__name__)

# Concept: chunked reading. A PDF can be tens of megabytes. Reading the whole
# file into memory just to hash it wastes RAM. Reading 1 MiB at a time keeps memory
# use flat no matter how big the file is, and the hash is the same either way.
_CHUNK_SIZE = 1024 * 1024  # 1 MiB


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 1 MiB chunks."""
    # Concept: SHA-256 is a fingerprint. Same bytes always give the same 64-character
    # hex string, and any change to the bytes changes the string. That lets us ask
    # "is this file still exactly what we saved?" without keeping the file around.
    digest = hashlib.sha256()
    with path.open("rb") as f:
        # Concept: the walrus-style loop. f.read(n) returns b"" at end of file, which
        # is falsy, so the loop stops when there is nothing left to read.
        while chunk := f.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def download_pdf(paper: Paper, dest_dir: Path, client: httpx.Client) -> tuple[Path, str]:
    """Download one paper's PDF into dest_dir. Returns (final_path, sha256_hex)."""
    # Concept: fail before touching the disk. We fetch and validate the bytes first,
    # so a bad response never creates any file at all.
    response = client.get(paper.pdf_url)
    # raise_for_status turns 4xx and 5xx answers into httpx.HTTPStatusError, so a
    # missing paper stops the download instead of saving the error page as a PDF.
    response.raise_for_status()
    body = response.content

    # Concept: magic bytes. Every real PDF starts with the text "%PDF". arXiv
    # occasionally returns an HTML error page with status 200, which passes
    # raise_for_status. Checking the first bytes catches that case.
    if not body.startswith(b"%PDF"):
        raise ValueError(f"{paper.key}: response is not a PDF (starts with {body[:20]!r})")

    # Concept: the fingerprint of the exact bytes we are about to store.
    sha256_hex = hashlib.sha256(body).hexdigest()

    # parents=True creates missing parent folders. exist_ok=True means an existing
    # folder is not an error.
    dest_dir.mkdir(parents=True, exist_ok=True)
    # The name includes the version (paper.key is e.g. "2005.11401v4"), so two
    # editions of one paper land in two different files and never overwrite each other.
    dest = dest_dir / f"{paper.key}.pdf"
    part = dest.with_suffix(".pdf.part")

    # Concept: atomic write. We write to a temporary ".part" file first, then rename
    # it to the final name with os.replace. A rename on the same disk is all-or-nothing:
    # if the program crashes midway, only the ".part" file is left behind, and nothing
    # named "<key>.pdf" ever exists in a half-written state.
    try:
        part.write_bytes(body)
        os.replace(part, dest)
    except BaseException:
        # Cleanup on any failure, including Ctrl+C. missing_ok=True means it is fine
        # if the write never created the file. Then re-raise so the caller sees the error.
        part.unlink(missing_ok=True)
        raise

    log.info("pdf_downloaded", key=paper.key, bytes=len(body), sha256=sha256_hex, path=str(dest))
    return dest, sha256_hex


def is_up_to_date(path: Path, expected_sha256: str) -> bool:
    """True only if the file exists and its current hash matches the expected one."""
    # Concept: idempotency. Running the same step twice should give the same result
    # and not redo work. Before downloading again, we check whether the file we already
    # have still matches the fingerprint recorded in the manifest. If it does, we skip
    # the download. If the file is missing or changed, we download again.
    if not path.is_file():
        return False
    # Hashing is the only reliable check. A file that exists but was corrupted or
    # edited by hand has the wrong hash, so it counts as not up to date.
    return sha256_file(path) == expected_sha256


def make_client(timeout: float = 60.0) -> httpx.Client:
    """Build the HTTP client used for downloads."""
    # Concept: an explicit timeout. Without one, a stalled server can hang the run
    # forever. timeout is in seconds and applies to each network step.
    # follow_redirects=True is needed because arXiv PDF links can redirect.
    # The User-Agent names this tool, so the arXiv operators can see who is calling.
    # It holds no personal information.
    return httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": "research-agent/0.1"},
    )
