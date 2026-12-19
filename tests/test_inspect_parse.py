"""Tests for parse inspection. They use hand-made blocks, so no PDF files are needed.

Concept: a test fixture built in code. Each test builds the exact block list it
needs, so the expected flag is obvious from reading the test. A real PDF would hide
the cause: a test that fails on a PDF could be failing for ten reasons at once.
"""

import pytest

from research_agent.ingestion.inspect_parse import ParseStats, inspect_blocks, render_report
from research_agent.schemas import Block

# A sentence of ordinary prose, with no symbols. Used to build healthy text.
PROSE = "the quick brown fox jumps over the lazy dog " * 8  # about 360 characters


def healthy_blocks() -> list[Block]:
    """Three pages, each with one heading and four prose blocks.

    Every rule passes on this input: 15 blocks, 3 headings (20 percent), about 1400
    characters per page, no symbols, and no empty page.
    """
    blocks: list[Block] = []
    for page in (1, 2, 3):
        blocks.append(Block(page=page, text="Section heading", font_size=14.0, is_heading=True))
        for _ in range(4):
            blocks.append(Block(page=page, text=PROSE, font_size=10.0, is_heading=False))
    return blocks


def test_healthy_paper_has_no_flags() -> None:
    stats = inspect_blocks("healthy", healthy_blocks(), n_pages=3)
    assert stats.flags == []
    assert stats.empty_pages == []


def test_no_headings_flag_fires_when_no_block_is_a_heading() -> None:
    blocks = [b.model_copy(update={"is_heading": False}) for b in healthy_blocks()]
    stats = inspect_blocks("x", blocks, n_pages=3)
    assert "no headings" in stats.flags
    # Zero headings also means fewer than three, so both flags fire, as designed.
    assert "few headings" in stats.flags


def test_few_headings_flag_fires_with_two_headings() -> None:
    blocks = healthy_blocks()
    # Turn all but two of the headings into body text.
    demoted = []
    headings_seen = 0
    for b in blocks:
        if b.is_heading and headings_seen >= 2:
            demoted.append(b.model_copy(update={"is_heading": False}))
        else:
            if b.is_heading:
                headings_seen += 1
            demoted.append(b)
    stats = inspect_blocks("x", demoted, n_pages=3)
    assert "few headings" in stats.flags
    assert "no headings" not in stats.flags


def test_empty_pages_flag_fires_and_lists_the_missing_page() -> None:
    # Keep only pages 1 and 3, so page 2 has no blocks at all.
    blocks = [b for b in healthy_blocks() if b.page != 2]
    stats = inspect_blocks("x", blocks, n_pages=3)
    assert stats.empty_pages == [2]
    assert "empty pages" in stats.flags


def test_low_text_flag_fires_on_sparse_pages() -> None:
    blocks = [Block(page=1, text="short line", font_size=10.0, is_heading=False)]
    stats = inspect_blocks("x", blocks, n_pages=3)
    assert "low text" in stats.flags


def test_possible_scan_flag_fires_on_almost_no_text() -> None:
    blocks = [Block(page=1, text="scan", font_size=10.0, is_heading=False)]
    stats = inspect_blocks("x", blocks, n_pages=1)
    assert "possible scan" in stats.flags


def test_equation_heavy_flag_fires_on_symbol_dense_text() -> None:
    math = "x^2 + y_i = (a+b)/c * [d] {e} | f ~ g; " * 60
    blocks = [Block(page=p, text=math, font_size=10.0, is_heading=False) for p in (1, 2, 3)]
    # Add headings so only the symbol rule is being tested.
    blocks += [Block(page=p, text="Heading", font_size=14.0, is_heading=True) for p in (1, 2, 3)]
    stats = inspect_blocks("x", blocks, n_pages=3)
    assert stats.symbol_ratio > 0.30
    assert "equation heavy" in stats.flags
    assert "equation heavy" not in inspect_blocks("healthy", healthy_blocks(), 3).flags


def test_heading_flood_flag_fires_when_most_blocks_are_headings() -> None:
    blocks = [Block(page=1, text=f"Line {i}", font_size=12.0, is_heading=True) for i in range(10)]
    blocks.append(Block(page=1, text=PROSE * 3, font_size=10.0, is_heading=False))
    stats = inspect_blocks("x", blocks, n_pages=1)
    # 10 of 11 blocks are headings, which is far above the 25 percent limit.
    assert "heading flood" in stats.flags
    assert "heading flood" not in inspect_blocks("healthy", healthy_blocks(), 3).flags


def test_symbol_ratio_on_a_known_string() -> None:
    # "a+b=c!" has 6 characters. Three of them (+, =, !) are symbols, so 3 / 6 = 0.5.
    blocks = [Block(page=1, text="a+b=c!", font_size=10.0, is_heading=False)]
    stats = inspect_blocks("x", blocks, n_pages=1)
    assert stats.symbol_ratio == pytest.approx(0.5)


def test_symbol_ratio_ignores_spaces_and_letters() -> None:
    # Spaces count toward the length but are never symbols, so the share is 0.
    blocks = [Block(page=1, text="plain words only", font_size=10.0, is_heading=False)]
    stats = inspect_blocks("x", blocks, n_pages=1)
    assert stats.symbol_ratio == 0.0


def test_report_rows_are_sorted_by_flag_count_descending() -> None:
    clean = inspect_blocks("clean", healthy_blocks(), n_pages=3)
    # A paper with no blocks at all triggers many flags, so it must be the first row.
    broken = inspect_blocks("broken", [], n_pages=3)
    assert len(broken.flags) > len(clean.flags)

    report = render_report([clean, broken])
    lines = report.splitlines()
    rows = [line for line in lines if line.startswith(("clean", "broken"))]
    assert rows[0].startswith("broken")
    assert rows[1].startswith("clean")


def test_report_totals_line_and_flag_counts() -> None:
    clean = inspect_blocks("clean", healthy_blocks(), n_pages=3)
    broken = inspect_blocks("broken", [], n_pages=3)
    report = render_report([clean, broken])

    assert "Totals: 2 papers, 1 with at least one flag" in report
    # Every flag name appears in the totals, even when its count is zero.
    assert "  no headings: 1" in report
    assert "  heading flood: 0" in report


def test_report_handles_no_papers() -> None:
    report = render_report([])
    assert "Totals: 0 papers, 0 with at least one flag" in report


def test_parse_stats_fields_are_filled() -> None:
    stats = inspect_blocks("k", healthy_blocks(), n_pages=3)
    assert isinstance(stats, ParseStats)
    assert stats.key == "k"
    assert stats.n_pages == 3
    assert stats.n_blocks == 15
    assert stats.n_headings == 3
    assert stats.chars_per_page == pytest.approx(stats.chars_total / 3)
