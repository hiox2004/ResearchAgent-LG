"""Chunking: turn parsed PDF blocks into retrieval-sized, citable chunks.

What: `chunk_blocks` takes the `Block` list the PDF parser produced for one paper and
returns `Chunk` objects, each one a passage of at most about 1500 characters with its
exact page, its section and a hash of its text. Why: a language model cannot search a
whole paper at once, and a retriever that returns a 40-page document is useless as
evidence. Small passages are what we index, rank and cite. How it fits: the build
step parses each PDF into blocks, calls `chunk_blocks`, and writes the chunks next to
the corpus manifest. Every chunk records `CHUNKER_VERSION` and `parser_version`, so a
change to these rules can be detected later and the chunks rebuilt.

The function is deterministic: the same blocks and the same settings always give the
same chunks, with the same ids and hashes. That is what lets a gold answer that names
"paper + page + quote" keep working across runs.
"""

import hashlib
import re
from dataclasses import dataclass

from research_agent.schemas import Block, Chunk

# Concept: a version string stored on every chunk. If we change how chunks are cut
# (say, a new overlap rule), we bump this value. Old chunks then still say which rules
# made them, and a comparison of two runs shows exactly which corpus was rebuilt.
CHUNKER_VERSION = "chunk-2"

# The section name used for any text that appears before the first heading.
FRONT_MATTER = "Front matter"

# Headings whose following blocks are reference lists (noise for retrieval).
# Concept: noise in retrieval. A bibliography is full of author names, years and
# titles. A query about "attention" would match dozens of reference lines that
# mention the word in a paper title, and none of those lines answers the question.
_REFERENCE_HEADINGS = frozenset({"references", "bibliography"})

# Concept: normalizing a heading. Headings in papers look like "6 References",
# "A. Bibliography" or "References:". This regex removes the leading section number
# or single-letter label, so all of those compare equal to "references".
_LEADING_LABEL = re.compile(r"^[\s\d\W_]*(?:[a-z][.)]\s+)?")

# Concept: resuming after the references. Appendices and late sections (Limitations, Ethics)
# often come AFTER the bibliography and hold real answers (extra results, prompts, details).
# chunk-1 resumed only at a heading starting with "Appendix", so lettered appendices
# ("A Additional results", "B.1 Prompts") and a post-references Limitations section were
# lost (ADR 002 appendix-loss weakness). A heading ends the drop state if it is:
#   - "Appendix ...";
#   - a letter label with a dotted number ("A.1 Details") or a bare letter and then a
#     capitalised word with no comma ("A Additional results", "B. Prompt templates");
#   - a known late section word ("limitations", "ethics", "broader impact", "supplementary").
# The comma and two-word rules are there to keep reference-list lines such as "A. Vaswani,
# N. Shazeer ..." (an author initial, a surname, a comma) from being taken for appendix headings.
_RESUME_LETTERED = re.compile(r"^[A-Z](?:\.\d+)+\.?\s+\S|^[A-Z]\.?\s+[A-Z][a-z]+(?:\s+[A-Za-z]+)+$")
_RESUME_WORDS = ("limitation", "ethic", "broader impact", "supplementary", "appendix")


def _resumes_after_references(heading: str) -> bool:
    """True if a heading seen inside a reference list marks the start of real content."""
    if "," in heading:
        return False
    if _RESUME_LETTERED.match(heading):
        return True
    return _normalize_heading(heading).startswith(_RESUME_WORDS)


# Concept: sentence boundary. We split only after ". ", "? " or "! " (a sentence end
# followed by a space). The lookbehind keeps the punctuation in the earlier sentence,
# and the space itself is consumed by the split, so we re-join with a single space.
_SENTENCE_END = re.compile(r"(?<=[.?!]) ")


@dataclass
class _Group:
    """A run of body blocks that share one page and one section."""

    page: int
    section: str
    texts: list[str]


def chunk_blocks(
    blocks: list[Block],
    *,
    arxiv_id: str,
    arxiv_version: int,
    pdf_sha256: str,
    source_type: str = "paper",
    max_chars: int = 1500,
    overlap_chars: int = 200,
    min_chars: int = 40,
    parser_version: str = "parse-1",
) -> list[Chunk]:
    """Cut one document's blocks into chunks, in reading order, numbered from 0."""
    # Concept: doc_id. One arXiv edition is one document. The same "id + version" format
    # as Paper.key keeps chunks of two editions of a paper from colliding.
    doc_id = f"{arxiv_id}v{arxiv_version}"

    chunks: list[Chunk] = []
    for group in _group_blocks(blocks):
        for text in _pack_group(group.texts, max_chars=max_chars, overlap_chars=overlap_chars):
            # Strip here so the stored text, its hash and the length check all agree.
            text = text.strip()
            # Concept: a minimum size. A one-line stub such as a figure label or a page
            # number carries no answer, and it would only add noise to search results.
            if len(text) < min_chars:
                continue
            # Concept: chunk_index is assigned only to kept chunks, so the indices are
            # sequential with no gaps. Using len(chunks) as the next index guarantees it.
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}:{index}",
                    doc_id=doc_id,
                    arxiv_id=arxiv_id,
                    arxiv_version=arxiv_version,
                    chunk_index=index,
                    page=group.page,
                    section=group.section,
                    text=text,
                    # Concept: content hash. sha256 of the exact text gives a fingerprint.
                    # If the text changes, the hash changes; equal hashes mean duplicates.
                    content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    pdf_sha256=pdf_sha256,
                    parser_version=parser_version,
                    chunker_version=CHUNKER_VERSION,
                    source_type=source_type,
                )
            )
    return chunks


def _normalize_heading(text: str) -> str:
    """Lowercase a heading and strip its numbering and trailing punctuation."""
    without_label = _LEADING_LABEL.sub("", text.lower())
    return without_label.strip(" \t.:;-")


def _group_blocks(blocks: list[Block]) -> list[_Group]:
    """Walk the blocks in order, tracking the section, and group the body text."""
    groups: list[_Group] = []
    section = FRONT_MATTER
    # Concept: a state flag. Once a references heading is seen, every block is dropped
    # until an appendix heading turns the flag off again. A flag is simpler than trying
    # to look ahead, and it follows the reading order of the document.
    in_references = False
    # `current` is the group we are adding to. A heading sets it to None, so the next
    # body block always starts a new group. This is what keeps chunks from spanning a
    # heading boundary.
    current: _Group | None = None

    for block in blocks:
        if block.is_heading:
            name = block.text.strip()
            if not name:
                # An empty heading carries no section name, so it is ignored.
                continue
            if in_references:
                # Inside a reference list, only an appendix-like heading matters.
                if _resumes_after_references(name):
                    in_references = False
            elif _normalize_heading(name) in _REFERENCE_HEADINGS:
                in_references = True
            # The heading's text becomes the section name for what follows. It is not
            # added to any chunk, because the section is stored as its own field.
            section = name
            current = None
            continue

        if in_references:
            continue
        text = block.text.strip()
        if not text:
            continue

        # Concept: page boundary. A new group starts when the page or section changes.
        # This is the rule that keeps a chunk on one page, so its page is exact.
        if current is None or current.page != block.page or current.section != section:
            current = _Group(page=block.page, section=section, texts=[])
            groups.append(current)
        current.texts.append(text)

    return groups


def _pack_group(texts: list[str], *, max_chars: int, overlap_chars: int) -> list[str]:
    """Turn one group's block texts into chunk texts, with overlap between pieces."""
    # Step 1: pack the blocks into pieces no longer than max_chars.
    pieces: list[str] = []
    buffer: str | None = None
    for text in texts:
        if len(text) > max_chars:
            # Too big for any packing: flush what we have, then split this block alone.
            if buffer is not None:
                pieces.append(buffer)
                buffer = None
            pieces.extend(_split_long_block(text, max_chars))
        elif buffer is None:
            buffer = text
        elif len(buffer) + len("\n\n") + len(text) <= max_chars:
            # Concept: greedy packing. Keep adding whole blocks while they still fit.
            # If the whole group fits, this loop leaves one piece, which is the "one chunk"
            # case. Blocks are never cut here, only at the packing step.
            buffer = f"{buffer}\n\n{text}"
        else:
            pieces.append(buffer)
            buffer = text
    if buffer is not None:
        pieces.append(buffer)

    # Step 2: overlap. Each piece after the first starts with the tail of the piece
    # before it. Concept: overlap. When a cut falls in the middle of an answer, the answer
    # is split between two chunks. Repeating a short tail at the start of the next chunk
    # means the straddling sentence appears whole in at least one chunk, so a search that
    # matches it still finds it. The cost is a little duplicated text in the index.
    chunks: list[str] = []
    for index, piece in enumerate(pieces):
        if index == 0:
            chunks.append(piece)
            continue
        tail = _overlap_tail(pieces[index - 1], overlap_chars)
        # The single space joins the tail to the piece. That is the "+ 1" in the bound
        # max_chars + overlap_chars + 1 that the tests check.
        chunks.append(f"{tail} {piece}" if tail else piece)
    return chunks


def _split_long_block(text: str, max_chars: int) -> list[str]:
    """Split one block that is longer than max_chars, preferring sentence boundaries."""
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            # A single sentence too big for any piece has no safe boundary left, so it is
            # cut by the hard-cut rule below.
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(_hard_cut(sentence, max_chars))
        elif not current:
            current = sentence
        elif len(current) + 1 + len(sentence) <= max_chars:
            current = f"{current} {sentence}"
        else:
            # Concept: sentence boundaries. We close the piece at a sentence end rather
            # than in the middle of a sentence. A reader and a retriever both keep the
            # meaning of a whole sentence, so a cut between sentences costs much less.
            pieces.append(current)
            current = sentence
    if current:
        pieces.append(current)
    return pieces


def _hard_cut(text: str, max_chars: int) -> list[str]:
    """Cut text that has no usable sentence boundary, at the last space before max_chars."""
    pieces: list[str] = []
    rest = text
    while len(rest) > max_chars:
        # rfind searches for the last space at index 0..max_chars, so the piece before
        # it fits in max_chars. Concept: a word is the smallest unit a reader needs, so we
        # never split a word when a space is available.
        cut = rest.rfind(" ", 0, max_chars + 1)
        if cut <= 0:
            # A run of characters with no space at all (for example a long URL or a hash).
            # No word boundary exists, so we cut at the size limit and accept the split.
            cut = max_chars
        pieces.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        pieces.append(rest)
    return pieces


def _overlap_tail(piece: str, overlap_chars: int) -> str:
    """Return the last overlap_chars characters of piece, starting at a word boundary."""
    if overlap_chars <= 0:
        return ""
    start = len(piece) - overlap_chars
    if start <= 0:
        # The whole piece is shorter than the overlap, so all of it is the tail.
        return piece
    return _cut_forward(piece, start)


def _cut_forward(text: str, start: int) -> str:
    """Return text from the first word starting at or after index start."""
    # Concept: cut forward. Starting the tail in the middle of a word would hand the reader
    # a broken fragment ("ocessing" instead of "processing"). So we move the start forward
    # to the next space, and the tail then begins on a whole word. That makes the tail
    # shorter than overlap_chars, never longer.
    if text[start - 1].isspace():
        return text[start:].lstrip()
    for index in range(start, len(text)):
        if text[index].isspace():
            return text[index + 1 :].lstrip()
    # No space after start means the tail would be part of one long word, so we return
    # nothing rather than a broken fragment.
    return ""
