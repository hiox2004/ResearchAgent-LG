"""Parse inspection: flag papers whose parser output looks suspicious.

What: `inspect_blocks` turns one paper's parsed blocks into a `ParseStats` record
plus a list of warning flags ("no headings", "equation heavy", ...). `render_report`
prints many of those records as one plain-text table, worst papers first. Why: the
parser is a heuristic. A two-column layout, a table or a scanned page can produce
text that reads fine at a glance but is wrong. If we trust it blindly, every chunk
and every gold answer built on top of it inherits the damage. Counting the symptoms
per paper tells a human which papers to look at first. How it fits: the parser
(parse.py) produces the blocks, scripts/inspect_parse.py calls these functions on
every corpus PDF and saves the report to data/parse_inspection.txt. This module
takes blocks as a parameter and never opens a PDF, so its tests need no PDF files.
"""

from dataclasses import dataclass

from research_agent.schemas import Block

# Concept: named thresholds. These numbers are judgement calls, not laws. Keeping them
# as named constants at the top means a reader sees every rule in one place, and tuning
# one is a one-line change instead of a magic number hidden inside a condition.
MIN_HEADINGS = 3  # fewer headings than this and the section structure is probably lost
MIN_CHARS_PER_PAGE = 800  # a normal text page of a paper is well above this
MIN_CHARS_TOTAL = 2000  # less text than this for a whole paper suggests an image scan
MAX_SYMBOL_RATIO = 0.30  # more symbols than this suggests math, or a garbled table
MAX_HEADING_SHARE = 0.25  # over a quarter headings suggests body lines were read as headings

# Concept: a fixed order for the flag names. The report prints the per-flag totals in
# this order every time, so two reports can be compared line by line.
FLAG_NAMES = (
    "no headings",
    "few headings",
    "empty pages",
    "low text",
    "equation heavy",
    "possible scan",
    "heading flood",
)


# Concept: dataclass. It is a plain record: a class whose fields are declared once and
# which gets __init__ and __repr__ generated for free. Unlike the pydantic models in
# schemas.py it does no validation, which is fine here because only inspect_blocks
# builds it, from data that has already been validated.
@dataclass
class ParseStats:
    key: str  # the paper's edition key, e.g. "2005.11401v4"
    n_pages: int
    n_blocks: int
    n_headings: int
    chars_total: int  # number of characters of text across all blocks
    chars_per_page: float
    empty_pages: list[int]  # 1-based page numbers that have no block at all
    symbol_ratio: float  # share of symbols among all characters (see _symbol_ratio)
    flags: list[str]  # human-readable warnings; empty means the parse looks healthy


def _symbol_ratio(text: str) -> float:
    """Share of characters that are neither letters/digits nor whitespace.

    Concept: a cheap signal for math and tables. Ordinary prose is mostly letters,
    digits and spaces. Equations, matrices and garbled glyphs are full of +, =, ^,
    brackets and stray symbols, so a high share points at a parse that went wrong or
    at a paper that is mostly formulas. The denominator is ALL characters, spaces
    included, so the result reads as "what fraction of the text is symbols".
    """
    if not text:
        return 0.0  # no text means no symbols; avoids dividing by zero
    # Concept: generator expression. sum() over a generator counts without building a
    # list in memory. str.isalnum() and str.isspace() are the Unicode-aware checks, so
    # accented letters count as letters rather than symbols.
    symbols = sum(1 for ch in text if not ch.isalnum() and not ch.isspace())
    return symbols / len(text)


def inspect_blocks(key: str, blocks: list[Block], n_pages: int) -> ParseStats:
    """Measure one paper's parse and list the warning flags it triggers."""
    n_blocks = len(blocks)
    n_headings = sum(1 for block in blocks if block.is_heading)
    chars_total = sum(len(block.text) for block in blocks)

    # Concept: guarded division. A document with zero pages would divide by zero, so
    # its density is reported as 0.0 instead of crashing the whole inspection run.
    chars_per_page = chars_total / n_pages if n_pages > 0 else 0.0

    # Concept: set for fast membership. Collect the pages that have at least one block,
    # then the empty pages are the page numbers in 1..n_pages that are missing from it.
    # A page the parser skipped entirely usually means a figure-only page or a failed
    # read, and it is easy to miss when only the totals are looked at.
    pages_with_blocks = {block.page for block in blocks}
    empty_pages = [p for p in range(1, n_pages + 1) if p not in pages_with_blocks]

    # Join all block text once, so the symbol count sees the same string a reader would.
    symbol_ratio = _symbol_ratio("".join(block.text for block in blocks))

    # Each rule is an independent `if`, so one paper can carry several flags at once.
    # "no headings" and "few headings" both fire at zero headings on purpose: the first
    # says exactly what happened, the second says the same thing in the threshold's terms.
    flags: list[str] = []
    if n_headings == 0:
        flags.append("no headings")
    if n_headings < MIN_HEADINGS:
        flags.append("few headings")
    if empty_pages:
        flags.append("empty pages")
    if chars_per_page < MIN_CHARS_PER_PAGE:
        flags.append("low text")
    if symbol_ratio > MAX_SYMBOL_RATIO:
        flags.append("equation heavy")
    if chars_total < MIN_CHARS_TOTAL:
        # A PDF with almost no text layer is usually a scanned image. The parser cannot
        # read it, so any chunk from it would be empty or noise.
        flags.append("possible scan")
    # Guard n_blocks > 0 first: with no blocks the share is undefined, not 100 percent.
    if n_blocks > 0 and n_headings / n_blocks > MAX_HEADING_SHARE:
        flags.append("heading flood")

    return ParseStats(
        key=key,
        n_pages=n_pages,
        n_blocks=n_blocks,
        n_headings=n_headings,
        chars_total=chars_total,
        chars_per_page=chars_per_page,
        empty_pages=empty_pages,
        symbol_ratio=symbol_ratio,
        flags=flags,
    )


def render_report(stats: list[ParseStats]) -> str:
    """Return a plain-text table, one row per paper, worst first, then the totals."""
    # Concept: sort key with a tuple. Sorting by (-number of flags, key) puts the most
    # flagged papers at the top, and breaks ties by paper key, so the output is the same
    # on every run instead of depending on the order the manifest happened to list them.
    ordered = sorted(stats, key=lambda s: (-len(s.flags), s.key))

    # Concept: explicit annotation. The header is a tuple of str, and the rows list must
    # say so too; otherwise the type checker infers a tuple of exact literals and rejects
    # the data rows that follow.
    header: tuple[str, ...] = (
        "paper",
        "pages",
        "blocks",
        "heads",
        "chars/pg",
        "empty",
        "sym%",
        "flags",
    )
    rows: list[tuple[str, ...]] = [header]
    for s in ordered:
        rows.append(
            (
                s.key,
                str(s.n_pages),
                str(s.n_blocks),
                str(s.n_headings),
                f"{s.chars_per_page:.0f}",
                str(len(s.empty_pages)),
                f"{s.symbol_ratio * 100:.1f}",
                "; ".join(s.flags) or "-",
            )
        )

    # Concept: column alignment. Each column is as wide as its longest cell, so the
    # numbers line up under the header in a monospace terminal or a text editor.
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    # Concept: zip(strict=True). Each row and widths have the same length by construction,
    # so strict=True makes Python raise if that ever stops being true, instead of silently
    # dropping the extra cells.
    lines = [
        "  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip()
        for row in rows
    ]
    # The dashed rule under the header is a common way to mark where the header ends.
    lines.insert(1, "-" * len(lines[0]))

    flagged = sum(1 for s in stats if s.flags)
    lines.append("")
    lines.append(f"Totals: {len(stats)} papers, {flagged} with at least one flag")
    for name in FLAG_NAMES:
        # Counting every flag name, even ones that never fire, makes a zero visible.
        # A missing line would look like a flag that was forgotten, not one that is clean.
        count = sum(1 for s in stats if name in s.flags)
        lines.append(f"  {name}: {count}")
    return "\n".join(lines) + "\n"
