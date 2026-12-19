"""Tests for the reranking retriever in research_agent.retrieval.rerank.

Most tests are offline and fast: they use a FakeReranker whose scores we control, so the
expected order is obvious. The one real-model test is marked `slow` and is skipped by
default, because it downloads a cross-encoder the first time.
Run it on purpose with: uv run python -m pytest tests/test_rerank.py -m slow -q
"""

import pytest

from research_agent.evals.retriever import RetrievedItem
from research_agent.retrieval import rerank
from research_agent.retrieval.rerank import CrossEncoderReranker, RerankRetriever


class FakeBase:
    """A base retriever that returns a fixed list and records the k it was asked for."""

    name = "fake-base"

    def __init__(self, items: list[RetrievedItem]) -> None:
        self.items = items
        self.calls: list[int] = []

    def retrieve(self, query: str, k: int) -> list[RetrievedItem]:
        self.calls.append(k)
        return self.items[:k]


class FakeReranker:
    """Scores each text with a dict lookup, or with its length when no dict is given."""

    def __init__(self, table: dict[str, float] | None = None) -> None:
        self.table = table
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        if self.table is None:
            return [float(len(t)) for t in texts]
        return [self.table[t] for t in texts]


def _item(arxiv_id: str, text: str, score: float = 0.0, page: int = 1) -> RetrievedItem:
    return RetrievedItem(
        arxiv_id=arxiv_id, page=page, text=text, score=score, chunk_id=f"{arxiv_id}-{page}"
    )


def test_reranker_changes_the_order_and_keeps_top_k() -> None:
    items = [
        _item("a", "short"),
        _item("b", "a much longer passage about the topic"),
        _item("c", "medium length"),
    ]
    base = FakeBase(items)
    retriever = RerankRetriever(base, FakeReranker(), fetch_k=3)

    result = retriever.retrieve("query", k=2)

    # Length-based scores: "b" is longest, then "c", then "a". The base order was a, b, c.
    assert [item.arxiv_id for item in result] == ["b", "c"]
    assert len(result) == 2


def test_base_retriever_is_called_with_fetch_k_not_k() -> None:
    base = FakeBase([_item("a", "x"), _item("b", "yy")])
    retriever = RerankRetriever(base, FakeReranker(), fetch_k=7)

    retriever.retrieve("query", k=2)

    assert base.calls == [7]


def test_reranker_receives_the_query_and_every_candidate_text() -> None:
    base = FakeBase([_item("a", "first"), _item("b", "second")])
    reranker = FakeReranker()
    RerankRetriever(base, reranker, fetch_k=5).retrieve("my question", k=1)

    assert reranker.calls == [("my question", ["first", "second"])]


def test_scores_are_replaced_and_other_fields_are_unchanged() -> None:
    original = _item("a", "some text", score=0.91, page=4)
    base = FakeBase([original])
    retriever = RerankRetriever(base, FakeReranker({"some text": 3.5}), fetch_k=5)

    (result,) = retriever.retrieve("query", k=1)

    assert result.score == pytest.approx(3.5)
    # Everything except the score comes through exactly as the base retriever gave it.
    assert result.arxiv_id == original.arxiv_id
    assert result.page == original.page
    assert result.text == original.text
    assert result.chunk_id == original.chunk_id
    # The base item itself is untouched: items are frozen, and model_copy made a new one.
    assert original.score == pytest.approx(0.91)


def test_ties_keep_the_base_order() -> None:
    items = [_item("first", "aaa"), _item("second", "bbb"), _item("third", "ccc")]
    # Every text gets the same reranker score, so the stable sort must keep the base order.
    reranker = FakeReranker({"aaa": 1.0, "bbb": 1.0, "ccc": 1.0})
    retriever = RerankRetriever(FakeBase(items), reranker, fetch_k=3)

    result = retriever.retrieve("query", k=3)

    assert [item.arxiv_id for item in result] == ["first", "second", "third"]


def test_empty_base_result_returns_empty_and_skips_the_reranker() -> None:
    reranker = FakeReranker()
    retriever = RerankRetriever(FakeBase([]), reranker, fetch_k=5)

    assert retriever.retrieve("query", k=3) == []
    assert reranker.calls == []


def test_default_name_is_rerank() -> None:
    assert RerankRetriever(FakeBase([]), FakeReranker()).name == "rerank"


# ---- CrossEncoderReranker: checks that do NOT load the model ---------------


class _LoadSpy:
    """Stands in for fastembed's TextCrossEncoder. Any attempt to load a model fails the test."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("the cross-encoder model was loaded when it should not be")


@pytest.fixture
def no_model_load(monkeypatch: pytest.MonkeyPatch) -> None:
    # monkeypatch swaps the name inside the module for one test and restores it afterwards.
    monkeypatch.setattr(rerank, "TextCrossEncoder", _LoadSpy)


def test_cross_encoder_construction_does_not_load_model(no_model_load: None) -> None:
    reranker = CrossEncoderReranker()
    assert reranker._model is None


def test_cross_encoder_score_of_nothing_returns_empty_without_loading(no_model_load: None) -> None:
    reranker = CrossEncoderReranker()
    assert reranker.score("query", []) == []
    assert reranker._model is None


# ---- CrossEncoderReranker: the one real-model test (needs a download) ------


@pytest.mark.slow
def test_cross_encoder_real_model_scores_relevant_text_higher() -> None:
    reranker = CrossEncoderReranker()
    query = "How does attention work in transformers?"
    relevant = "Self-attention computes weighted sums of value vectors using query-key similarity."
    unrelated = "The recipe calls for two cups of flour and a pinch of salt."

    relevant_score, unrelated_score = reranker.score(query, [relevant, unrelated])

    assert isinstance(relevant_score, float)
    assert relevant_score > unrelated_score
