"""Tests for research_agent.evals.quote_check and the PDF text helpers it relies on.

What this checks: quotes are found on the right page, wrong pages and too-short or
empty quotes are rejected, case and spacing differences are forgiven, a line-break
hyphen is joined, and a ligature matches its two-letter form.
Why it matters: gold answers are only as good as this check. A check that accepts
a quote that is not on the page would let a wrong gold answer through unnoticed.
How: each test writes a tiny PDF into tmp_path with pymupdf, so these tests never
read the real corpus and need no network.
"""

from pathlib import Path

import pymupdf
import pytest

from research_agent.evals.quote_check import find_quote_pages, normalize, verify_quote


def make_pdf(path: Path, pages: list[list[tuple[float, float, str]]]) -> Path:
    """Write a PDF with one page per list. Each item is (x, y, text) for one line."""
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        for x, y, text in lines:
            # Concept: insert_text places one line at a point, measured from the top-left
            # corner in points. Two calls give two separate lines, which lets a test
            # place a word break exactly where it wants one.
            page.insert_text((x, y), text)
    doc.save(path)
    doc.close()
    return path


def test_exact_quote_found_on_right_page(tmp_path: Path) -> None:
    pdf = make_pdf(
        tmp_path / "a.pdf",
        [
            [(72, 72, "Introduction to the method")],
            [(72, 72, "Retrieval-augmented generation combines a retriever with a generator.")],
        ],
    )
    quote = "Retrieval-augmented generation combines a retriever with a generator."
    assert verify_quote(pdf, 2, quote) is True


def test_wrong_page_is_rejected(tmp_path: Path) -> None:
    pdf = make_pdf(
        tmp_path / "a.pdf",
        [
            [(72, 72, "Introduction to the method")],
            [(72, 72, "Retrieval-augmented generation combines a retriever with a generator.")],
        ],
    )
    quote = "Retrieval-augmented generation combines a retriever with a generator."
    assert verify_quote(pdf, 1, quote) is False


def test_case_and_extra_spaces_are_ignored(tmp_path: Path) -> None:
    pdf = make_pdf(
        tmp_path / "a.pdf",
        [[(72, 72, "Dense   Passage  Retrieval uses two encoders for questions.")]],
    )
    # Different case and single spaces where the PDF had several: still the same quote.
    assert verify_quote(pdf, 1, "dense passage retrieval USES two encoders for questions.")


def test_line_break_hyphen_is_joined(tmp_path: Path) -> None:
    # "inter-" ends one line and "national" starts the next. The PDF stores the word
    # split; the quote is typed as one word. The hyphen rule must join them.
    pdf = make_pdf(
        tmp_path / "a.pdf",
        [[(72, 90, "inter-"), (72, 108, "national benchmarks and their scoring rules.")]],
    )

    assert normalize("inter-\nnational") == "international"
    assert verify_quote(pdf, 1, "international benchmarks and their scoring rules")


def test_too_short_quote_is_rejected(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "a.pdf", [[(72, 72, "The model is trained on text.")]])
    # Present on the page, but only 9 characters: too short to count as evidence.
    assert verify_quote(pdf, 1, "The model") is False
    assert verify_quote(pdf, 1, "") is False


def test_page_out_of_range_is_rejected(tmp_path: Path) -> None:
    pdf = make_pdf(
        tmp_path / "a.pdf",
        [[(72, 72, "The model is trained on a large corpus of text.")]],
    )
    quote = "The model is trained on a large corpus of text."
    assert verify_quote(pdf, 0, quote) is False
    assert verify_quote(pdf, 2, quote) is False


def test_find_quote_pages_lists_every_match(tmp_path: Path) -> None:
    quote = "Retrieval-augmented generation combines a retriever with a generator."
    pdf = make_pdf(
        tmp_path / "a.pdf",
        [
            [(72, 72, quote)],
            [(72, 72, "Nothing relevant is written on this page at all.")],
            [(72, 72, quote)],
        ],
    )
    assert find_quote_pages(pdf, quote) == [1, 3]
    assert find_quote_pages(pdf, "Nothing relevant is written on this page") == [2]
    # A quote below the minimum length returns no pages, the same rule as verify_quote.
    assert find_quote_pages(pdf, "Nothing") == []


def test_ligature_matches_two_letter_form() -> None:
    # PDFs often store the single "ﬁ" ligature character. NFKC turns it into "fi",
    # so a quote typed with plain letters still matches. Tested directly because
    # the base PDF font cannot draw this glyph.
    assert normalize("ﬁnd") == "find"
    assert normalize("Ofﬁce") == "office"


def test_curly_quotes_and_dashes_match_plain_ones() -> None:
    assert normalize("“state–of–the–art”") == '"state-of-the-art"'
    assert normalize("it\u2019s") == "it's"


def test_hyphenation_difference_between_quote_and_page_is_tolerated(tmp_path):
    # The page breaks "retrieval-" / "augmented" across lines; the quote is written
    # with the hyphen kept. Both must be treated as the same text.
    import pymupdf

    from research_agent.evals.quote_check import verify_quote

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "We study retrieval-")
    page.insert_text((72, 90), "augmented generation for question answering.")
    path = tmp_path / "h.pdf"
    doc.save(path)
    assert verify_quote(path, 1, "We study retrieval-augmented generation for question answering.")


def test_quote_wrapping_inside_one_column_of_a_two_column_page(tmp_path: Path) -> None:
    # Concept: a two-column page. Each column is one paragraph of two lines, and the two
    # columns share the same line heights. Read line by line, the page interleaves them
    # ("left 1, right 1, left 2, right 2"), so a sentence that wraps inside the left column
    # is broken up by right-column words. The verifier must still find it, because the
    # paragraph (block) reading keeps the column together.
    doc = pymupdf.open()
    page = doc.new_page()
    # insert_textbox fills a rectangle with wrapped text, giving one block per column.
    left = pymupdf.Rect(40, 60, 290, 120)
    right = pymupdf.Rect(320, 60, 570, 120)
    page.insert_textbox(left, "the evaluator scores each retrieved document and then")
    page.insert_textbox(right, "unrelated words from the other column of this page")
    pdf = tmp_path / "two_col.pdf"
    doc.save(pdf)
    doc.close()
    quote = "the evaluator scores each retrieved document and then"
    assert verify_quote(pdf, 1, quote) is True
    assert find_quote_pages(pdf, quote) == [1]
    # A quote stitched across the two columns is still not on the page as written.
    assert verify_quote(pdf, 1, "the evaluator unrelated words") is False


# --- review fix: a hyphen followed by a line break must match "hyphen then space" ---------------


def test_hyphen_then_space_quote_matches_a_pdf_line_break() -> None:
    """Real DPR quote: PDF has 'Lucene-' newline 'BM25'; the search hit has 'Lucene- BM25'."""
    from research_agent.provenance.quote_match import contains, normalize

    page = normalize("a strong Lucene-\nBM25 system greatly by 9%-19% absolute in\nterms of top-20")
    quote = normalize("a strong Lucene- BM25 system greatly by 9%-19% absolute in terms of top-20")
    assert contains(page, quote)


@pytest.mark.parametrize(
    "altered",
    [
        "a strong lucene- bm25 system greatly by 9%-29% absolute in terms of top-20",  # number
        "a strong lucene- bm25 system not greatly by 9%-19% absolute in terms of top-20",  # word
        "a strong lucene- bm25 system greatly by 9%-19% absolute in terms of top-100",  # number
    ],
)
def test_near_miss_quotes_are_still_rejected(altered: str) -> None:
    from research_agent.provenance.quote_match import contains, normalize

    page = normalize("a strong Lucene-\nBM25 system greatly by 9%-19% absolute in\nterms of top-20")
    assert not contains(page, normalize(altered))
