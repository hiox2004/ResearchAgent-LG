"""PDF text access: read the text of each page, and find a paper's PDF by arXiv id.

What: three functions. `page_texts` returns the text of every page of one PDF, in
line order; `page_block_texts` returns it in paragraph (block) order, which keeps the
sentences of a two-column page together. `pdf_for_arxiv_id` looks up an arXiv id in
the corpus manifest and returns the path of its PDF on disk. Why: the eval code needs
to check gold answers ("does this quote really appear on page 3 of 2005.11401?") and a
human needs to read a page while writing questions. Both need the same two steps: find
the file, then extract its text. How it fits: scripts/show_pages.py is a thin CLI over
these functions, and evals/quote_check.py reads both orders through a cache.
"""

from pathlib import Path

import pymupdf

from research_agent.config import settings
from research_agent.ingestion.seeds import SNAPSHOT_VERSION
from research_agent.provenance.corpus_manifest import load_manifest

# Name of the manifest file inside the data folder. It is written by the ingestion
# step (see provenance/corpus_manifest.py), so both places must agree on it.
MANIFEST_NAME = "corpus_manifest.json"


def page_texts(pdf_path: Path) -> list[str]:
    """Return the text of every page. Index 0 is page 1."""
    # Concept: context manager. `with` closes the PDF file when the block ends, even
    # if an error happens midway. An open PDF holds a file handle on Windows, and an
    # open handle would block later deletes or renames of the same file.
    with pymupdf.open(pdf_path) as doc:
        # Concept: sort=True. PDF text is stored in the order the writer drew it, which
        # for a two-column paper is often "left column line 1, right column line 1".
        # sort=True asks PyMuPDF to order the text by position on the page, so each
        # column reads top to bottom and the sentences of a quote stay together.
        # Concept: str(...). PyMuPDF's stubs type get_text as returning a union (text,
        # or structured dicts) because other modes return other shapes. Mode "text" always
        # returns a str, so str() only tells the type checker what we already know.
        return [str(page.get_text("text", sort=True)) for page in doc]


def page_block_texts(pdf_path: Path) -> list[str]:
    """Return the text of every page in block (paragraph) order. Index 0 is page 1.

    Why a second reading order: on a two-column page, `page_texts` sorts *lines* by
    position, so a left-column line and the right-column line at the same height come
    out next to each other and a sentence that wraps over two lines is interleaved with
    the other column. A quote copied from such a paragraph can then never match, even
    though it is really on the page. Block mode keeps each paragraph (a PyMuPDF "block")
    together, which is also how the chunker reads pages (see ingestion/parse.py), so a
    quote verified this way is one a chunk can actually contain.
    """
    with pymupdf.open(pdf_path) as doc:
        pages: list[str] = []
        for page in doc:
            # Concept: "blocks" mode returns tuples (x0, y0, x1, y1, text, block_no, type).
            # type 0 is text and 1 is an image, so images are skipped. sort=True orders
            # the blocks top-to-bottom, then left-to-right, by their top-left corner.
            blocks = page.get_text("blocks", sort=True)
            pages.append("\n".join(str(b[4]) for b in blocks if b[6] == 0))
        return pages


def pdf_for_arxiv_id(arxiv_id: str, data_dir: Path | None = None) -> Path:
    """Return the path of the PDF for an arXiv id, using the highest stored version."""
    # Concept: default argument. None means "use the configured data folder". Doing it
    # this way (not `data_dir: Path = settings.data_dir`) reads the setting at call
    # time, so a test or a caller can pass a different folder without touching settings.
    base = settings.data_dir if data_dir is None else data_dir
    manifest = load_manifest(base / MANIFEST_NAME, SNAPSHOT_VERSION)

    # One arXiv id can have several editions (v1, v2, ...), each a separate entry with
    # its own PDF. Quotes are checked against the newest edition, so pick the highest
    # version number among the matches.
    matches = [e for e in manifest.entries.values() if e.arxiv_id == arxiv_id]
    if not matches:
        raise FileNotFoundError(
            f"No PDF for arXiv id {arxiv_id!r} in {base / MANIFEST_NAME}. "
            "Check the id, or run the ingestion step to download it."
        )
    latest = max(matches, key=lambda e: e.arxiv_version)

    # pdf_path is stored relative to the data folder with forward slashes. Joining it
    # onto the data folder turns it back into a real path on this machine (Windows or
    # Linux), because Path understands both separators.
    return base / latest.pdf_path
