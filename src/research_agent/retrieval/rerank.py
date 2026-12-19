"""Reranking: a second, more careful pass over the candidates a retriever found.

What: `CrossEncoderReranker` wraps a small ONNX cross-encoder model from `fastembed` and
scores (query, passage) pairs. `RerankRetriever` wraps ANY retriever: it asks the base
retriever for more candidates than the caller wants, rescores them with a reranker, and
returns the best k. Why: the first-stage retriever (vector or BM25) is fast but coarse, and
the top few results often contain the right passage at the wrong rank. How it fits: it is
itself a `Retriever` (same `name` and `retrieve(query, k)` contract from evals/retriever.py),
so the eval runner compares "vector" against "vector + rerank" with no special casing.
"""

from typing import Protocol

from fastembed.rerank.cross_encoder import TextCrossEncoder

from research_agent.evals.retriever import RetrievedItem, Retriever


# Concept: typing.Protocol, as in evals/retriever.py. Any object with a `score(query, texts)`
# method counts as a Scorer, with no inheritance needed. That is duck typing made explicit:
# the real CrossEncoderReranker satisfies it, and so does a tiny fake object in a test.
class Scorer(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


# A small English cross-encoder trained on the MS MARCO passage-ranking task. About 80 MB,
# runs on CPU through ONNX, and needs no API key.
DEFAULT_RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"

# Concept: bi-encoder vs cross-encoder. The embedding model used for indexing is a
# BI-ENCODER: it encodes the query and each passage SEPARATELY into vectors, then compares
# them with a dot product. Because a passage's vector does not depend on the query, all
# passages can be embedded once, ahead of time, and searched quickly. A CROSS-ENCODER
# reads the query and the passage TOGETHER in one forward pass, so it can model how the
# two words relate to each other. That is more accurate, but it cannot be precomputed
# (every query needs a fresh pass per candidate), so it is slow. That trade-off is why we
# run it only on a short list of candidates, never on the whole corpus.


class CrossEncoderReranker:
    """Scores (query, passage) pairs with a real cross-encoder model, run locally.

    Concept: lazy loading, the same pattern as FastEmbedder. Loading the model takes about
    25 seconds the first time, so the constructor only records the name. The model is loaded
    on the first call that actually has texts to score, then cached on the instance.
    """

    def __init__(self, model_name: str = DEFAULT_RERANKER) -> None:
        self.model_name = model_name
        # Not loaded yet. The first non-empty call to `score` fills this in.
        self._model: TextCrossEncoder | None = None

    def _loaded(self) -> TextCrossEncoder:
        """Return the cross-encoder, loading it on first use and caching it."""
        if self._model is None:
            self._model = TextCrossEncoder(self.model_name)
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Return one relevance score per text, in the same order as the input.

        Concept: raw scores. The values are unbounded logits (for example 10.0 or -11.4),
        not probabilities between 0 and 1. Higher means more relevant. They are meaningful
        only for ordering the candidates of ONE query. Comparing a score from one query with
        a score from another query tells you nothing, so never threshold them globally.
        """
        if not texts:
            # Nothing to score: return early and never pay the cost of loading the model.
            return []
        # The library returns numpy floats; convert to plain Python floats at this boundary,
        # the same way the embedding code does, so callers never see numpy types.
        return [float(s) for s in self._loaded().rerank(query, texts)]


class RerankRetriever:
    """A retriever that improves another retriever's ranking with a reranker.

    How it works, in three steps:
      1. Ask the base retriever for `fetch_k` candidates, not the final `k`.
      2. Score every candidate's text against the query with the reranker.
      3. Sort by the new score and keep the top `k`.

    Concept: why fetch_k is larger than k. A cross-encoder can only fix the order of
    passages it SEES. If the right passage is ranked 15th by the base retriever and we only
    fetch 5, the reranker never gets the chance to promote it. So we widen the net (fetch_k,
    default 20) and let the expensive model choose the best k from that wider pool.
    """

    def __init__(
        self,
        base: Retriever,
        reranker: Scorer,
        fetch_k: int = 20,
        name: str = "rerank",
    ) -> None:
        self.base = base
        self.reranker = reranker
        self.fetch_k = fetch_k
        # The eval runner reports results under this name, so it should say what was run.
        self.name = name

    def retrieve(self, query: str, k: int) -> list[RetrievedItem]:
        candidates = self.base.retrieve(query, self.fetch_k)
        if not candidates:
            # Nothing to rerank. Returning early also avoids calling the reranker with no texts.
            return []

        scores = self.reranker.score(query, [item.text for item in candidates])

        # Concept: replacing the score. The base retriever's score (say, cosine similarity)
        # is on a different scale from the reranker's, so the old number must not leak into
        # the result. `model_copy(update=...)` builds a new frozen item with only `score`
        # changed, so arxiv_id, page, text and chunk_id are kept exactly as they were.
        rescored = [
            item.model_copy(update={"score": score})
            for item, score in zip(candidates, scores, strict=True)
        ]

        # Concept: stable sort. Python's sort keeps the original order of items that compare
        # equal. Sorting on the negative score would also work, but `reverse=True` is clearer.
        # On a tie, the candidate the base retriever ranked higher stays first.
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored[:k]
