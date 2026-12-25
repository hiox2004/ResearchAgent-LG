"""Tests for the appendix supplement gold set (evals/gold/appendix_v1.json).

What: checks that the file loads with the shared loader, that every question id is
unique, that every question covers a different paper, that no question text contains
its paper's arXiv id, that every quote is 8 to 40 words, and that every quote really
appears on its page of the PDF (skipped when the PDFs are not on this machine).
Why: this set measures whether chunk-2 keeps appendix content that chunk-1 dropped.
A quote that is not on its page, or a question that gives its paper away, would make
the measurement wrong without any error showing. How it fits: the PDF check uses the
real quote checker (research_agent.evals.quote_check); nothing here runs retrieval.
"""

import pytest

from research_agent.config import ROOT
from research_agent.evals.gold import load_gold
from research_agent.evals.quote_check import verify_quote
from research_agent.ingestion.pdf_text import pdf_for_arxiv_id

GOLD_PATH = ROOT / "evals" / "gold" / "appendix_v1.json"
HAS_PDFS = (ROOT / "data" / "pdfs").exists()


def test_appendix_set_loads_with_the_shared_loader():
    gold = load_gold(GOLD_PATH)
    assert gold.version == "appendix-v1"
    assert gold.snapshot_version == "eval-snapshot-v1"
    assert gold.review_status == "agent-drafted, mechanically verified, not human-reviewed"
    assert len(gold.questions) == 14


def test_question_ids_are_unique():
    gold = load_gold(GOLD_PATH)
    ids = [q.id for q in gold.questions]
    assert len(ids) == len(set(ids))


def test_each_question_is_about_a_different_paper():
    gold = load_gold(GOLD_PATH)
    papers = [q.expected[0].arxiv_id for q in gold.questions]
    assert len(papers) == len(set(papers)) == 14


def test_no_question_names_its_paper_by_arxiv_id():
    gold = load_gold(GOLD_PATH)
    for q in gold.questions:
        for passage in q.expected:
            assert passage.arxiv_id not in q.question, q.id


def test_quotes_are_between_8_and_40_words():
    gold = load_gold(GOLD_PATH)
    for q in gold.questions:
        for passage in q.expected:
            words = len(passage.quote.split())
            assert 8 <= words <= 40, (q.id, words)


def test_all_questions_are_in_the_test_split():
    gold = load_gold(GOLD_PATH)
    assert {q.split for q in gold.questions} == {"test"}


@pytest.mark.skipif(not HAS_PDFS, reason="data/pdfs not present; quote check needs the PDFs")
def test_every_quote_is_on_its_page_of_the_pdf():
    gold = load_gold(GOLD_PATH)
    failures = []
    for q in gold.questions:
        for passage in q.expected:
            pdf = pdf_for_arxiv_id(passage.arxiv_id)
            if not verify_quote(pdf, passage.page, passage.quote):
                failures.append((q.id, passage.arxiv_id, passage.page))
    assert failures == []
