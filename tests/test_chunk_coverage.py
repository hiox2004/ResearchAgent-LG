"""Tests for the gold-coverage check."""

from research_agent.evals.chunk_coverage import check_coverage
from research_agent.evals.gold import ExpectedPassage, GoldQuestion, GoldSet
from research_agent.schemas import Chunk

QUOTE = "we propose a new method that retrieves passages and then generates an answer"


def chunk(page: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"A:{page}",
        doc_id="Av1",
        arxiv_id="A",
        arxiv_version=1,
        chunk_index=page,
        page=page,
        section="S",
        text=text,
        content_hash="h",
        pdf_sha256="p",
        parser_version="parse-1",
        chunker_version="chunk-1",
    )


def gold() -> GoldSet:
    q = GoldQuestion(
        id="q1",
        question="?",
        qtype="single-fact",
        expected=[ExpectedPassage(arxiv_id="A", page=2, quote=QUOTE)],
    )
    return GoldSet(version="v", snapshot_version="s", review_status="r", questions=[q])


def test_quote_in_a_chunk_on_its_page_is_covered():
    report = check_coverage(gold(), {"A": [chunk(2, "intro " + QUOTE + " more")]})
    assert report.covered == 1 and report.rate == 1.0 and not report.missing


def test_quote_only_on_the_wrong_page_is_reported_missing():
    # The text exists, but on page 3: a page-exact answer key must not count it.
    report = check_coverage(gold(), {"A": [chunk(3, QUOTE)]})
    assert report.covered == 0 and report.missing[0][:3] == ("q1", "A", 2)


def test_paper_with_no_chunks_is_missing_not_a_crash():
    assert check_coverage(gold(), {}).covered == 0
