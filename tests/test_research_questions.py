"""Tests for the multi-step research question file (evals/research/questions.json).

What: checks that the file loads, has the agreed header and about 20 questions, that ids are
unique and well formed, that each question has 2 to 4 facts with a valid kind, that every fact
is from a seed paper (never a distractor), that quotes are at least 40 characters, that no
question text reuses a fact's quote, and (when data/pdfs exists) that every quote is on its
stated page of the PDF. Why: a question file with a wrong page or a quote that is not on the
page would make every research score wrong without any error showing. How it fits: this file
is the only test that reads the real question set; the scoring tests use fakes. The PDF check
uses the real quote checker and is skipped on machines without the corpus.
"""

import pytest

from research_agent.config import ROOT
from research_agent.evals.quote_check import normalize, verify_quote
from research_agent.evals.research_score import VALID_KINDS, load_questions
from research_agent.ingestion.pdf_text import pdf_for_arxiv_id
from research_agent.ingestion.seeds import SEEDS

QUESTIONS_PATH = ROOT / "evals" / "research" / "questions.json"
HAS_PDFS = (ROOT / "data" / "pdfs").exists()
SEED_IDS = {arxiv_id for arxiv_id, _topic, _note in SEEDS}


@pytest.fixture(scope="module")
def questions():
    return load_questions(QUESTIONS_PATH)


@pytest.fixture(scope="module")
def raw_doc():
    import json

    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def test_header_states_how_the_set_was_made(raw_doc):
    assert raw_doc["version"] == "research-v0"
    assert raw_doc["review_status"] == "agent-drafted, mechanically verified; not human-reviewed"


def test_about_twenty_questions_with_unique_ids(questions):
    assert 15 <= len(questions) <= 25
    assert all(qid.startswith("r") and qid[1:].isdigit() for qid in questions)


def test_each_question_is_multi_step_and_has_a_valid_kind(questions):
    for q in questions.values():
        assert q.kind in VALID_KINDS, q.id
        assert 2 <= len(q.facts) <= 4, q.id
        # Concept: a multi-step question needs facts from more than one paper, except where a
        # question deliberately asks for one paper's chain of statements.
        assert len({f.arxiv_id for f in q.facts}) >= 2, q.id


def test_fact_ids_are_well_formed_and_unique(questions):
    seen = set()
    for q in questions.values():
        for index, fact in enumerate(q.facts, start=1):
            assert fact.id == f"{q.id}f{index}", fact.id
            assert fact.id not in seen
            seen.add(fact.id)


def test_every_fact_is_from_a_seed_paper(questions):
    # Concept: distractor papers are retrieved by topic search and are never gold. Only the
    # frozen seed list may be used as an answer source.
    for q in questions.values():
        for fact in q.facts:
            assert fact.arxiv_id in SEED_IDS, (q.id, fact.arxiv_id)


def test_quotes_are_long_enough_and_pages_are_positive(questions):
    for q in questions.values():
        for fact in q.facts:
            assert len(fact.quote) >= 40, (q.id, fact.id)
            assert fact.page >= 1, (q.id, fact.id)


def test_question_text_does_not_reuse_a_fact_quote(questions):
    for q in questions.values():
        question_norm = normalize(q.question)
        for fact in q.facts:
            assert normalize(fact.quote) not in question_norm, (q.id, fact.id)


@pytest.mark.skipif(not HAS_PDFS, reason="data/pdfs not present; quote check needs the PDFs")
def test_every_quote_is_on_its_page_of_the_pdf(questions):
    failures = []
    for q in questions.values():
        for fact in q.facts:
            pdf = pdf_for_arxiv_id(fact.arxiv_id)
            if not verify_quote(pdf, fact.page, fact.quote):
                failures.append((q.id, fact.id, fact.arxiv_id, fact.page))
    assert failures == []
