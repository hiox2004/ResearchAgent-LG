"""PDF parsing: turn a paper's PDF into an ordered list of Blocks with heading flags.

What: `parse_pdf` reads every page of one PDF and returns `Block` objects in reading
order. Each block is one paragraph-sized piece of text, with its page number, its
dominant font size, and an `is_heading` flag. Why: the chunker needs to know where
the sections start so every chunk can carry its section name ("Related Work"), and
it needs to throw away the tiny figure labels that would otherwise pollute the text.
A plain page text dump (see pdf_text.py) has none of that structure. How it fits:
this module sits between the raw PDF and the chunker (build_chunks.py). Its output
is `Block`, defined in schemas.py, so a bad parse can be inspected before any chunk
is made. PARSER_VERSION is stored with every chunk, so a rule change here is
visible in the run manifests.

The heuristics are deliberately simple. A PDF does not say "this is a heading"; it
only says "this text is 12-point bold". So we infer structure from font size and
weight, measured against the size that the paper uses for its body text.
"""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pymupdf

from research_agent.schemas import Block

# Concept: a version string stored with the output. If the rules below change, bump
# this, and every chunk built from the old rules can be recognised and rebuilt.
PARSER_VERSION = "parse-1"

# Concept: dominant-font heuristics. A block's "dominant size" is the font size that
# carries the most characters in it, not the size of its first character. A heading
# written in 12 pt followed by a sentence in 10 pt still has a dominant size of 10 if
# the sentence is longer, so a single odd span cannot flip the classification.
# Character weighting means long runs dominate over short ones, which is what we want.
_BODY_SIZE_STEP = 0.5  # body size is measured to the nearest half point

# Concept: tiny text. Figure labels (4.9 to 7.4 pt in the measured corpus) and footnote
# marks are far smaller than body text (about 10 pt). Keeping them would put "Figure 3
# axis ticks" into the middle of a paragraph. Anything under 80% of the body size is
# dropped. 0.8 leaves room for slightly smaller captions without losing real text.
_TINY_RATIO = 0.8

# Concept: heading signals. A block is a heading candidate when it is bold OR at least
# 15% larger than body text. Both checks are needed: many papers use bold body-size
# run-in headings, and some use larger non-bold titles. The 1.15 factor absorbs the
# small size differences that appear inside one document.
_HEADING_LARGER_RATIO = 1.15

# Concept: shape limits for headings. A heading is short (at most 2 lines, at most 100
# characters) and does not end with a full stop. Long bold paragraphs and bold sentences
# are common in papers (bold "Contributions." run-ins, bold table captions) and would
# otherwise be mistaken for headings. The full stop is the strongest cue that a line
# is prose and not a title.
_HEADING_MAX_LINES = 2
_HEADING_MAX_CHARS = 100

# Concept: letter count. A block with fewer than 3 letters is a page number, a symbol,
# or a stray mark ("*", "2", "fig."). It carries no evidence, so it is dropped.
_MIN_LETTERS = 3

# Concept: all-caps headings. Some paper templates set section titles in capital letters
# at regular weight and body size ("2 RELATED WORK" at 9.6 pt, not bold). Bold and size
# miss them, so a short all-caps line is also a heading. The 4-letter minimum stops
# acronyms such as "GPT" or "NLP" from counting as section titles.
_MIN_CAPS_LETTERS = 4

# Concept: section numbers. Many papers print "1", "2.1", "A" as a separate block that
# sits just above the title ("Introduction"). Those blocks are not content. We merge them
# into the heading that follows so the section name reads "1 Introduction".
_SECTION_NUMBER = re.compile(r"^(\d+(\.\d+)*\.?|[A-Z])$")

# PyMuPDF stores font flags as bits. Bit 4 (value 16) means "bold". Checking the flag as
# well as the font name matters because some fonts are bold without "Bold" in their name.
_BOLD_FLAG = 16

_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class _RawBlock:
    """One text block of a page, measured but not yet classified."""

    page: int  # 1-based
    text: str  # lines joined, not yet whitespace-collapsed
    size: float  # dominant font size, unrounded
    bold: bool  # True if most characters are bold
    line_count: int


def _is_bold(font_name: str, flags: int) -> bool:
    # Concept: two independent signals. Font names like "Helvetica-Bold" or
    # "NimbusSanL-Medi" say so directly; the flag is set by the PDF writer and works
    # even when the name is opaque. Either one is enough.
    return "Bold" in font_name or "Medi" in font_name or bool(flags & _BOLD_FLAG)


def _join_lines(lines: list[str]) -> str:
    """Join the lines of one block, repairing words that a line break split with a hyphen."""
    text = ""
    for line in lines:
        if not text:
            text = line
        # Concept: hyphenation at a line end. "infer-" then "ence" was one word, so
        # we remove the hyphen and join with no space. The join happens only when the
        # next line starts with a lowercase letter. A capitalised or numeric start
        # ("state-" then "The") is a real hyphenated compound, so its hyphen stays.
        # Tradeoff (same as quote_check.py): a real compound split at a hyphen before a
        # lowercase word gets joined too. That is rarer than a broken word, so we accept it.
        elif text.endswith("-") and line[:1].islower():
            text = text[:-1] + line
        else:
            text = text + " " + line
    return text


def _read_page(page_number: int, page: pymupdf.Page, body_chars: Counter[float]) -> list[_RawBlock]:
    """Measure every text block on one page. Also counts characters per font size."""
    # Concept: sort=True again, but for the structured "dict" mode. PyMuPDF orders the
    # blocks by position, so a two-column paper gives the left column top to bottom,
    # then the right column. Without it, blocks come out in drawing order, which can
    # interleave the two columns and make sentences read as nonsense.
    # Concept: cast. PyMuPDF's type stubs describe this result as a union (plain text or a
    # dict), because other modes return other shapes. We asked for "dict", so we tell the
    # type checker the shape we know. cast() does nothing at runtime; it only narrows the
    # type, and the keys used below ("blocks", "lines", "spans") are documented PyMuPDF keys.
    data = cast(dict[str, Any], page.get_text("dict", sort=True))
    raw_blocks: list[_RawBlock] = []
    for block in data["blocks"]:
        # Concept: block type. PyMuPDF uses type 0 for text and type 1 for images. Only
        # text blocks have "lines", so image blocks are skipped here.
        if block["type"] != 0:
            continue

        line_texts: list[str] = []
        size_chars: Counter[float] = Counter()  # font size -> characters at that size
        bold_chars = 0
        total_chars = 0
        for line in block["lines"]:
            # Concept: spans. A line is split into spans wherever the font, size or colour
            # changes. Span texts already carry their own spaces, so we join them with
            # no separator. Each span is weighted by its characters, not counted once.
            line_text = "".join(span["text"] for span in line["spans"]).strip()
            if line_text:
                line_texts.append(line_text)
            for span in line["spans"]:
                n = len(span["text"].strip())
                if n == 0:
                    continue
                size_chars[round(span["size"], 1)] += n
                total_chars += n
                if _is_bold(span["font"], span["flags"]):
                    bold_chars += n
                # The document-wide tally uses the body-size step (0.5 pt), so 10.0 and
                # 10.2 count as the same size when we look for the body text below.
                body_chars[round(span["size"] / _BODY_SIZE_STEP) * _BODY_SIZE_STEP] += n

        if total_chars == 0 or not line_texts:
            continue  # whitespace-only block, nothing to keep

        dominant_size = size_chars.most_common(1)[0][0]
        raw_blocks.append(
            _RawBlock(
                page=page_number,
                text=_join_lines(line_texts),
                size=dominant_size,
                # "Most characters bold" rather than "any character bold": a bold word
                # inside a body paragraph should not make the whole paragraph a heading.
                bold=bold_chars * 2 > total_chars,
                line_count=len(line_texts),
            )
        )
    return raw_blocks


def _body_size(body_chars: Counter[float]) -> float:
    """The font size that carries the most characters in the whole PDF is the body size."""
    # Concept: the mode. Across a whole paper, body text is by far the most common
    # thing, so the most frequent size is the body size. Measuring over the whole
    # document (not one page) makes it stable: a title page or a table page cannot
    # shift the answer.
    return body_chars.most_common(1)[0][0]


def _classify_page(raw_blocks: list[_RawBlock], body: float) -> list[Block]:
    """Drop noise, decide heading or not, and merge section numbers into headings."""
    blocks: list[Block] = []
    # The number block waits here until we see whether the next block is a heading.
    pending_number: str | None = None

    for raw in raw_blocks:
        # Concept: size filter first. Tiny text is removed before anything else, so
        # figure labels cannot be taken for headings or count as content.
        if raw.size < _TINY_RATIO * body:
            continue

        # A section number is checked before the letter filter, because "1" has no
        # letters and would be dropped there. It is held back, not emitted.
        if _SECTION_NUMBER.match(raw.text):
            pending_number = raw.text
            continue

        # Concept: the letter filter. Stray digits and symbols have no evidence in them.
        if sum(ch.isalpha() for ch in raw.text) < _MIN_LETTERS:
            pending_number = None
            continue

        letters = sum(ch.isalpha() for ch in raw.text)
        # str.isupper() is True when every cased letter is uppercase; digits and
        # punctuation are ignored, so "2 RELATED WORK" counts as all caps.
        all_caps = raw.text.isupper() and letters >= _MIN_CAPS_LETTERS
        is_heading = (
            raw.line_count <= _HEADING_MAX_LINES
            and len(raw.text) <= _HEADING_MAX_CHARS
            and not raw.text.endswith(".")
            and (raw.bold or raw.size >= _HEADING_LARGER_RATIO * body or all_caps)
        )

        text = raw.text
        # Merge rule: only a heading takes the number that came right before it. A number
        # before a sentence is not a section number, so it is dropped with no effect.
        if pending_number is not None and is_heading:
            text = f"{pending_number} {text}"
        pending_number = None

        # Concept: whitespace collapse. PDF text carries newlines, tabs and doubled
        # spaces from the layout. One space between words is the form the chunker
        # and the quote check both expect.
        blocks.append(
            Block(
                page=raw.page,
                text=_WHITESPACE.sub(" ", text).strip(),
                font_size=round(raw.size, 1),
                is_heading=is_heading,
            )
        )
    # A number with no heading after it (the last block of a page) is dropped here:
    # on its own it is never useful content.
    return blocks


def parse_pdf(pdf_path: Path) -> list[Block]:
    """Parse one PDF into Blocks in reading order, with headings marked."""
    # Concept: two passes. The body size is a property of the whole document, so we
    # must measure every page before we can classify any block. Pass one collects the
    # measurements; pass two uses them. This is why the function does not classify
    # inside the page loop.
    body_chars: Counter[float] = Counter()
    # Concept: context manager. `with` closes the PDF even if a page fails to parse,
    # which matters on Windows, where an open handle blocks later deletes.
    with pymupdf.open(pdf_path) as doc:
        pages = [
            _read_page(number, page, body_chars)
            # doc.pages() yields each page; enumerate(start=1) numbers them 1-based for humans.
            for number, page in enumerate(doc.pages(), start=1)
        ]

    if not body_chars:
        return []  # no text at all (for example a scanned PDF)

    body = _body_size(body_chars)
    result: list[Block] = []
    for raw_blocks in pages:
        result.extend(_classify_page(raw_blocks, body))
    return result
