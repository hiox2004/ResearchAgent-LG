"""Tests for the chunk-2 rule that resumes content after a References heading.

Background for the reader: a paper's bibliography is noise for retrieval, so the chunker
drops every block after a "References" heading. Real papers often put appendices and a
Limitations section AFTER the bibliography, and chunk-1 lost them. chunk-2 ends the drop
state at a heading that looks like real content, and keeps refusing reference-list lines
that only look like headings. These tests pin down both sides of that rule.
"""

from research_agent.ingestion.chunking import (
    CHUNKER_VERSION,
    _resumes_after_references,
    chunk_blocks,
)
from research_agent.schemas import Block


def _body(text: str, page: int = 1) -> Block:
    """A normal body paragraph on the given page."""
    return Block(page=page, text=text, font_size=10.0, is_heading=False)


def _heading(text: str, page: int = 1) -> Block:
    """A section heading on the given page."""
    return Block(page=page, text=text, font_size=14.0, is_heading=True)


# --- Unit tests for the heading test itself -------------------------------------------


def test_appendix_headings_resume_content() -> None:
    # Teaching point: the word "Appendix" at the start is the clearest signal of real content.
    assert _resumes_after_references("Appendix A")
    assert _resumes_after_references("Appendix B Extra experiments")


def test_dotted_lettered_headings_resume_content() -> None:
    # Teaching point: "A.1" is a section number under appendix A, so it is never a reference.
    assert _resumes_after_references("A.1 Details")
    assert _resumes_after_references("B.2 Prompts")


def test_bare_letter_then_capitalised_words_resumes_content() -> None:
    # Teaching point: "A Additional results" is a letter label, then a capitalised title
    # with no comma. Reference entries almost always contain a comma after the names.
    assert _resumes_after_references("A Additional results")
    assert _resumes_after_references("B. Prompt templates")


def test_late_section_words_resume_content() -> None:
    # Teaching point: some papers put these sections after the bibliography.
    assert _resumes_after_references("Limitations")
    assert _resumes_after_references("Ethics Statement")
    assert _resumes_after_references("Broader Impact")
    assert _resumes_after_references("Supplementary Material")


def test_reference_list_lines_with_commas_do_not_resume() -> None:
    # Teaching point: a bibliography line such as "A. Vaswani, N. Shazeer" looks like a
    # lettered heading ("A." then a capital), but the comma is the giveaway. The comma
    # check runs first, so it wins.
    assert not _resumes_after_references("A. Vaswani, N. Shazeer")
    assert not _resumes_after_references("A Vaswani, N Shazeer, et al.")


def test_reference_and_acknowledgement_headings_do_not_resume() -> None:
    # Teaching point: these headings do not start the drop state again. They are not content.
    assert not _resumes_after_references("References")
    assert not _resumes_after_references("Acknowledgments")


# --- End-to-end test of chunk_blocks ---------------------------------------------------


def test_references_are_dropped_and_post_references_content_is_kept() -> None:
    # Reading order: body, References (with bibliography lines), a lettered appendix,
    # and then a Limitations section that comes after the bibliography in some papers.
    blocks = [
        _heading("Method", page=1),
        _body("The method body explains how the retriever scores each candidate passage.", page=1),
        _heading("References", page=8),
        _body(
            "[1] Smith, J. and Doe, A. A bibliography entry that must never reach the index.",
            page=8,
        ),
        # A reference line that looks like a lettered heading must not end the drop state.
        _heading("A. Vaswani, N. Shazeer, et al.", page=8),
        _body("Another bibliography entry about attention that must also be dropped.", page=8),
        # A real lettered appendix: resumes content and keeps its section name.
        _heading("A Additional results", page=9),
        _body(
            "The appendix reports extra ablations on the held-out split of the benchmark.", page=9
        ),
        _heading("Limitations", page=10),
        _body(
            "The study covers English benchmarks only, so the findings may not transfer.", page=10
        ),
    ]

    chunks = chunk_blocks(
        blocks,
        arxiv_id="2005.11401",
        arxiv_version=4,
        pdf_sha256="abc123",
    )

    texts = " ".join(c.text for c in chunks)
    # Body text before References is kept.
    assert "retriever scores each candidate" in texts
    # Reference lines, including the comma line that looked like a heading, are dropped.
    assert "bibliography entry" not in texts
    assert "must also be dropped" not in texts
    # The lettered appendix and the post-references Limitations are kept.
    assert "extra ablations" in texts
    assert "may not transfer" in texts
    # Each kept chunk carries its section name, and the reference sections never appear.
    assert [c.section for c in chunks] == ["Method", "A Additional results", "Limitations"]
    assert all(c.chunker_version == CHUNKER_VERSION for c in chunks)
