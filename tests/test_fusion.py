"""Tests for Reciprocal Rank Fusion and HybridRetriever.

Everything here runs in memory: FakeRetriever returns fixed lists, so no index, model or
network is needed. The tests check the ranking rules by hand-computed numbers, so a future
change that quietly alters the formula fails loudly.
"""

import pytest

from research_agent.evals.retriever import RetrievedItem
from research_agent.retrieval.fusion import HybridRetriever, reciprocal_rank_fusion


class FakeRetriever:
    """A retriever that returns a fixed list and records how it was called."""

    def __init__(self, name: str, items: list[RetrievedItem]) -> None:
        self.name = name
        self._items = items
        # Concept: recording calls. Storing the k we were asked for lets a test check what
        # HybridRetriever requested from each retriever, not just what came back.
        self.calls: list[int] = []

    def retrieve(self, query: str, k: int) -> list[RetrievedItem]:
        self.calls.append(k)
        return self._items[:k]


def chunk(
    chunk_id: str, arxiv_id: str = "2401.00001", page: int = 1, text: str = ""
) -> RetrievedItem:
    """Build an item with a chunk_id, the normal case from the real retrievers."""
    return RetrievedItem(arxiv_id=arxiv_id, page=page, text=text or chunk_id, chunk_id=chunk_id)


def test_item_ranked_first_by_both_lists_beats_item_ranked_first_by_one() -> None:
    # "a" is first in both lists; "b" is first in only one. Agreement must win.
    list_one = [chunk("a"), chunk("b")]
    list_two = [chunk("a"), chunk("c")]
    fused = reciprocal_rank_fusion([list_one, list_two])
    assert [item.chunk_id for item in fused] == ["a", "b", "c"]


def test_item_in_both_lists_outranks_items_in_one_list_at_similar_ranks() -> None:
    # "shared" is 2nd in both lists, so its score is 1/62 + 1/62 ≈ 0.0323. "solo_1" and
    # "solo_2" are each 1st in one list only, scoring 1/61 ≈ 0.0164. Appearing in both
    # lists at the same rank beats a single first place, so "shared" must come out on top.
    list_one = [chunk("solo_1"), chunk("shared")]
    list_two = [chunk("solo_2"), chunk("shared")]
    fused = reciprocal_rank_fusion([list_one, list_two])
    assert fused[0].chunk_id == "shared"


def test_fused_score_equals_hand_computed_sum() -> None:
    # "x" is rank 1 in the first list and rank 3 in the second: 1/(60+1) + 1/(60+3).
    list_one = [chunk("x"), chunk("y")]
    list_two = [chunk("y"), chunk("z"), chunk("x")]
    fused = {item.chunk_id: item.score for item in reciprocal_rank_fusion([list_one, list_two])}
    assert fused["x"] == pytest.approx(1 / 61 + 1 / 63)
    assert fused["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["z"] == pytest.approx(1 / 62)


def test_custom_k_const_changes_the_scores() -> None:
    fused = reciprocal_rank_fusion([[chunk("x")]], k_const=10)
    assert fused[0].score == pytest.approx(1 / 11)


def test_ties_keep_first_appearance_order() -> None:
    # Each item is rank 1 in exactly one list, so all scores tie at 1/61. The order must be
    # the order they first appeared: "first" from list one, then "second" from list two.
    list_one = [chunk("first")]
    list_two = [chunk("second")]
    fused = reciprocal_rank_fusion([list_one, list_two])
    assert [item.chunk_id for item in fused] == ["first", "second"]


def test_items_without_chunk_id_match_on_arxiv_id_page_and_text() -> None:
    # Same paper, page and text, but no chunk_id: these must count as ONE item, not two.
    same_passage_a = RetrievedItem(arxiv_id="2401.00001", page=3, text="attention is all")
    same_passage_b = RetrievedItem(
        arxiv_id="2401.00001", page=3, text="attention is all", score=9.0
    )
    # Same paper and page but different text: a different passage, so it stays separate.
    other_text = RetrievedItem(arxiv_id="2401.00001", page=3, text="something else")
    fused = reciprocal_rank_fusion([[same_passage_a, other_text], [same_passage_b]])
    assert len(fused) == 2
    assert fused[0].text == "attention is all"
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 61)


def test_fused_copy_keeps_fields_and_replaces_score() -> None:
    original = RetrievedItem(arxiv_id="2401.00002", page=5, text="body", score=0.8, chunk_id="c5")
    fused = reciprocal_rank_fusion([[original]])
    assert fused[0].arxiv_id == "2401.00002"
    assert fused[0].page == 5
    assert fused[0].chunk_id == "c5"
    assert fused[0].score == pytest.approx(1 / 61)


def test_empty_inputs_return_empty_list() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_hybrid_asks_each_retriever_for_fetch_k_and_returns_at_most_k() -> None:
    first = FakeRetriever("bm25", [chunk(f"b{i}") for i in range(10)])
    second = FakeRetriever("vector", [chunk(f"v{i}") for i in range(10)])
    hybrid = HybridRetriever([first, second], fetch_k=7)

    results = hybrid.retrieve("any query", k=3)

    assert first.calls == [7]
    assert second.calls == [7]
    assert len(results) == 3


def test_hybrid_is_deterministic() -> None:
    items_a = [chunk("a"), chunk("b"), chunk("c")]
    items_b = [chunk("c"), chunk("a"), chunk("d")]
    hybrid = HybridRetriever([FakeRetriever("x", items_a), FakeRetriever("y", items_b)])
    first_run = [item.chunk_id for item in hybrid.retrieve("q", k=4)]
    second_run = [item.chunk_id for item in hybrid.retrieve("q", k=4)]
    assert first_run == second_run


def test_hybrid_with_no_retrievers_returns_empty_list() -> None:
    assert HybridRetriever([]).retrieve("q", k=5) == []


def test_hybrid_with_all_empty_results_returns_empty_list() -> None:
    hybrid = HybridRetriever([FakeRetriever("x", []), FakeRetriever("y", [])])
    assert hybrid.retrieve("q", k=5) == []


def test_hybrid_has_a_name_for_reports() -> None:
    assert HybridRetriever([], name="my-hybrid").name == "my-hybrid"
