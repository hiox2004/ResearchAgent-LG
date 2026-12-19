"""Tests for the gold schema and the hit rule."""

import pytest
from pydantic import ValidationError

from research_agent.evals.gold import ExpectedPassage, GoldQuestion
from research_agent.evals.matching import relevance_flags
from research_agent.evals.retriever import RetrievedItem


def item(arxiv_id: str, page: int) -> RetrievedItem:
    return RetrievedItem(arxiv_id=arxiv_id, page=page)


def test_question_needs_at_least_one_expected_passage():
    with pytest.raises(ValidationError):
        GoldQuestion(id="q1", question="?", qtype="single-fact", expected=[])


def test_paper_level_ignores_page():
    expected = [ExpectedPassage(arxiv_id="A", page=3, quote="x")]
    flags, n = relevance_flags([item("B", 1), item("A", 9)], expected, "paper")
    assert flags == [0, 1] and n == 1


def test_page_level_requires_same_page():
    expected = [ExpectedPassage(arxiv_id="A", page=3, quote="x")]
    flags, _ = relevance_flags([item("A", 9), item("A", 3)], expected, "page")
    assert flags == [0, 1]


def test_repeated_hits_on_one_target_count_once():
    # Five chunks of the right paper must not look like five correct answers.
    expected = [ExpectedPassage(arxiv_id="A", page=1, quote="x")]
    flags, n = relevance_flags([item("A", 1)] * 5, expected, "paper")
    assert flags == [1, 0, 0, 0, 0] and n == 1


def test_comparison_question_has_two_targets():
    expected = [
        ExpectedPassage(arxiv_id="A", page=1, quote="x"),
        ExpectedPassage(arxiv_id="B", page=2, quote="y"),
    ]
    flags, n = relevance_flags([item("A", 1), item("C", 1), item("B", 2)], expected, "page")
    assert flags == [1, 0, 1] and n == 2


QUOTE = "we propose a new method that retrieves passages and then generates an answer"


def test_passage_level_needs_text_that_covers_the_quote():
    expected = [ExpectedPassage(arxiv_id="A", page=2, quote=QUOTE)]
    good = RetrievedItem(arxiv_id="A", page=2, text="Intro. " + QUOTE + " Next sentence.")
    unrelated = RetrievedItem(arxiv_id="A", page=2, text="completely different words here")
    wrong_page = RetrievedItem(arxiv_id="A", page=3, text=QUOTE)
    flags, n = relevance_flags([unrelated, wrong_page, good], expected, "passage")
    assert flags == [0, 0, 1] and n == 1


def test_passage_level_accepts_a_chunk_holding_most_of_a_split_quote():
    expected = [ExpectedPassage(arxiv_id="A", page=2, quote=QUOTE)]
    # The chunk boundary cut the quote; this chunk keeps the first ~70%.
    most = RetrievedItem(
        arxiv_id="A", page=2, text="we propose a new method that retrieves passages"
    )
    flags, _ = relevance_flags([most], expected, "passage")
    assert flags == [1]


def test_two_quotes_on_one_page_are_one_target_at_page_level():
    expected = [
        ExpectedPassage(arxiv_id="A", page=2, quote="first quote is long enough here"),
        ExpectedPassage(arxiv_id="A", page=2, quote="second quote is also long enough"),
    ]
    flags, n = relevance_flags([item("A", 2)], expected, "page")
    assert n == 1 and flags == [1]
