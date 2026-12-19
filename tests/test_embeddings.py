"""Tests for the embedding models in research_agent.models.embeddings.

Most tests here are fast and offline: they use HashEmbedder, or they check that
FastEmbedder does its work lazily without ever loading a model. The one real-model test
is marked `slow` and is skipped by default, because it downloads a model the first time.
Run it on purpose with: uv run python -m pytest tests/test_embeddings.py -m slow -q
"""

import math

import pytest

from research_agent.models import embeddings
from research_agent.models.embeddings import DEFAULT_MODEL, FastEmbedder, HashEmbedder


def _norm(vector: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vector))


def _cosine(a: list[float], b: list[float]) -> float:
    # Concept: cosine similarity. The dot product divided by both lengths. It measures the
    # angle between two vectors, so it ignores their size and compares only their direction.
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (_norm(a) * _norm(b))


# ---- HashEmbedder: the fake used by offline tests --------------------------


def test_hash_embedder_is_deterministic() -> None:
    first = HashEmbedder().embed_passages(["attention is all you need"])
    second = HashEmbedder().embed_passages(["attention is all you need"])
    assert first == second


def test_hash_embedder_has_the_requested_dim() -> None:
    assert len(HashEmbedder().embed_query("hello")) == 32
    assert len(HashEmbedder(dim=100).embed_query("hello")) == 100


def test_hash_embedder_vectors_are_unit_length() -> None:
    for vector in HashEmbedder().embed_passages(["one", "two words", "a longer sentence"]):
        assert _norm(vector) == pytest.approx(1.0)


def test_hash_embedder_different_texts_give_different_vectors() -> None:
    vectors = HashEmbedder().embed_passages(["transformers", "diffusion models"])
    assert vectors[0] != vectors[1]


def test_hash_embedder_is_case_insensitive() -> None:
    # The lowercasing rule in the fake: the same words in different case get one vector.
    embedder = HashEmbedder()
    assert embedder.embed_query("Attention") == embedder.embed_query("attention")


def test_hash_embedder_query_equals_passage_for_same_text() -> None:
    embedder = HashEmbedder()
    assert embedder.embed_query("same text") == embedder.embed_passages(["same text"])[0]


def test_hash_embedder_empty_list_returns_empty() -> None:
    assert HashEmbedder().embed_passages([]) == []


# ---- FastEmbedder: checks that do NOT load the model ----------------------


class _LoadSpy:
    """Stands in for fastembed's TextEmbedding. Any attempt to load a model fails the test.

    It keeps the real `list_supported_models` so the dimension lookup still works, and it
    makes the constructor raise, so a test fails loudly if the model is ever loaded early.
    """

    list_supported_models = staticmethod(embeddings.TextEmbedding.list_supported_models)

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("the embedding model was loaded when it should not be")


@pytest.fixture
def no_model_load(monkeypatch: pytest.MonkeyPatch) -> None:
    # Concept: monkeypatch. It swaps a name inside the module for the duration of one test
    # and restores it afterwards, so the spy cannot leak into other tests.
    monkeypatch.setattr(embeddings, "TextEmbedding", _LoadSpy)


def test_fast_embedder_construction_does_not_load_model(no_model_load: None) -> None:
    # If the constructor loaded the model, _LoadSpy would raise and this test would fail.
    FastEmbedder()


def test_fast_embedder_default_dim_is_384(no_model_load: None) -> None:
    embedder = FastEmbedder()
    assert embedder.name == DEFAULT_MODEL
    assert embedder.dim == 384


def test_fast_embedder_unknown_model_raises_value_error(no_model_load: None) -> None:
    with pytest.raises(ValueError):
        FastEmbedder("not-a-real/model")


def test_fast_embedder_empty_passages_return_empty_without_loading(no_model_load: None) -> None:
    assert FastEmbedder().embed_passages([]) == []


# ---- FastEmbedder: the one real-model test (needs a download) -------------


@pytest.mark.slow
def test_fast_embedder_real_model_ranks_related_sentences_higher() -> None:
    embedder = FastEmbedder()
    cat = "The cat sat on the mat."
    kitten = "A kitten is resting on a rug."
    unrelated = "Quantum chromodynamics describes how gluons bind quarks."

    # One batch call for all three sentences: this also exercises the batching path.
    vectors = embedder.embed_passages([cat, kitten, unrelated])

    assert len(vectors) == 3
    assert len(vectors[0]) == 384
    # BGE vectors come out (almost) unit length, so a loose tolerance is enough.
    assert _norm(vectors[0]) == pytest.approx(1.0, abs=1e-2)
    # Related sentences should score closer than an unrelated pair.
    assert _cosine(vectors[0], vectors[1]) > _cosine(vectors[0], vectors[2])


def test_query_instruction_defaults_to_empty_and_is_configurable():
    from research_agent.models.embeddings import BGE_QUERY_INSTRUCTION, FastEmbedder

    assert FastEmbedder().query_instruction == ""
    assert FastEmbedder(query_instruction=BGE_QUERY_INSTRUCTION).query_instruction.startswith(
        "Represent this sentence"
    )
