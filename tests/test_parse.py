"""Tests for research_agent.ingestion.parse: blocks, font-size rules and heading detection.

What this checks: body text becomes a non-heading block, a bold larger line becomes a
heading, tiny text is dropped, a section number is merged into the heading after it,
page numbers are 1-based, and a long bold paragraph is not mistaken for a heading.
Why it matters: the chunker stores the nearest heading as each chunk's section name.
If headings are misdetected, every citation points to the wrong section.
How: each test writes a tiny PDF into tmp_path with pymupdf, so these tests never
read the real corpus and need no network.
"""

from pathlib import Path

import pymupdf

from research_agent.ingestion.parse import PARSER_VERSION, parse_pdf


def make_pdf(path: Path, pages: list[list[tuple[float, float, str, float, str]]]) -> Path:
    """Write a PDF with one page per list. Each item is (x, y, text, size, fontname)."""
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        for x, y, text, size, fontname in lines:
            # Concept: insert_text places one line at a point, measured from the top-left
            # corner in points. "hebo" is Helvetica-Bold and "helv" is plain Helvetica, so a
            # test controls weight and size exactly. Separate calls keep the lines apart.
            page.insert_text((x, y), text, fontsize=size, fontname=fontname)
    doc.save(path)
    doc.close()
    return path


# A regular body paragraph at 10 pt. Used in several tests so there is a clear body size.
BODY = "This paragraph is ordinary body text that describes the method in plain words."


def test_body_text_is_not_a_heading(tmp_path: Path) -> None:
    pdf = make_pdf(
        tmp_path / "body.pdf",
        [[(72, 100, BODY, 10, "helv"), (72, 120, BODY, 10, "helv")]],
    )
    blocks = parse_pdf(pdf)
    assert blocks, "expected at least one block"
    body_blocks = [b for b in blocks if BODY[:30] in b.text]
    assert body_blocks
    assert all(not b.is_heading for b in body_blocks)
    assert all(b.font_size == 10.0 for b in body_blocks)


def test_bold_larger_short_line_is_a_heading(tmp_path: Path) -> None:
    pdf = make_pdf(
        tmp_path / "heading.pdf",
        [
            [
                (72, 100, "Related Work", 12, "hebo"),
                (72, 140, BODY, 10, "helv"),
                (72, 160, BODY, 10, "helv"),
            ]
        ],
    )
    headings = [b for b in parse_pdf(pdf) if b.is_heading]
    assert [h.text for h in headings] == ["Related Work"]
    assert headings[0].page == 1


def test_tiny_text_is_dropped(tmp_path: Path) -> None:
    # A 5 pt label is far below 80% of the 10 pt body size, so it is figure noise.
    pdf = make_pdf(
        tmp_path / "tiny.pdf",
        [
            [
                (72, 100, BODY, 10, "helv"),
                (72, 120, "axis tick label", 5, "helv"),
            ]
        ],
    )
    texts = [b.text for b in parse_pdf(pdf)]
    assert all("axis tick label" not in t for t in texts)
    assert any(BODY[:30] in t for t in texts)


def test_separate_section_number_merges_into_heading(tmp_path: Path) -> None:
    # The number "1" and the title "Introduction" are drawn as separate blocks, far apart
    # vertically, so the parser sees two blocks. The number must merge into the title.
    pdf = make_pdf(
        tmp_path / "number.pdf",
        [
            [
                (72, 100, "1", 12, "hebo"),
                (90, 100, "Introduction", 12, "hebo"),
                (72, 300, BODY, 10, "helv"),
            ]
        ],
    )
    blocks = parse_pdf(pdf)
    headings = [b.text for b in blocks if b.is_heading]
    assert headings == ["1 Introduction"]
    # The lone "1" must not survive as its own block.
    assert all(b.text != "1" for b in blocks)


def test_page_numbers_are_one_based_and_correct(tmp_path: Path) -> None:
    pdf = make_pdf(
        tmp_path / "two_pages.pdf",
        [
            [(72, 100, "Introduction", 12, "hebo"), (72, 140, BODY, 10, "helv")],
            [(72, 100, "Related Work", 12, "hebo"), (72, 140, BODY, 10, "helv")],
        ],
    )
    headings = [(b.page, b.text) for b in parse_pdf(pdf) if b.is_heading]
    assert headings == [(1, "Introduction"), (2, "Related Work")]


def test_long_bold_paragraph_is_not_a_heading(tmp_path: Path) -> None:
    # Two bold 12 pt lines of about 60 characters each: over 100 characters in total and
    # too long to be a title. The bold weight alone must not make it a heading.
    long_line_1 = "This bold run-in paragraph explains the contribution of the paper in"
    long_line_2 = "detail, and it keeps going well past the length of any real heading."
    pdf = make_pdf(
        tmp_path / "long_bold.pdf",
        [
            [
                (72, 100, long_line_1, 12, "hebo"),
                (72, 116, long_line_2, 12, "hebo"),
                (72, 200, BODY, 10, "helv"),
            ]
        ],
    )
    blocks = parse_pdf(pdf)
    long_blocks = [b for b in blocks if "run-in paragraph" in b.text]
    assert long_blocks
    assert all(not b.is_heading for b in long_blocks)


def test_parser_version_is_a_non_empty_string() -> None:
    assert isinstance(PARSER_VERSION, str)
    assert PARSER_VERSION
