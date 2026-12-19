"""Hybrid retrieval: fuse several ranked lists into one with Reciprocal Rank Fusion.

What: `reciprocal_rank_fusion` merges any number of ranked lists of `RetrievedItem`
into one list, and `HybridRetriever` wraps several `Retriever`s so the whole group
satisfies the same `Retriever` protocol. Why: keyword search (BM25) finds passages that
share exact terms such as "LoRA" or "FlashAttention", while vector search finds passages
that mean the same thing with different words. Each one misses things the other catches,
so combining them usually beats either alone. How it fits: `HybridRetriever` sits next to
`VectorRetriever` and the BM25 retriever in retrieval/, and the eval runner treats it
like any other retriever.
"""

from research_agent.evals.retriever import RetrievedItem, Retriever

# Concept: fusing by rank, not by score. BM25 scores are unbounded sums of term weights
# (say 14.2), while cosine similarities sit between -1 and 1 (say 0.71). They live on
# different scales, so adding or averaging them would let whichever retriever has the
# bigger numbers win by accident. A rank position (1st, 2nd, 3rd...) is comparable across
# any retriever, so RRF throws the raw scores away and uses only the order.
_DEFAULT_K_CONST = 60


def _identity(item: RetrievedItem) -> tuple[str, ...]:
    """The key that decides whether two results are the SAME passage."""
    # Concept: identity. The same chunk can come back from two retrievers as two separate
    # objects. A non-empty chunk_id is the most precise key, so we use it when present.
    # Older or simpler retrievers may leave chunk_id empty; then the passage is identified
    # by (arxiv_id, page, text), which is the best we can do without a chunk id.
    if item.chunk_id:
        return ("chunk", item.chunk_id)
    return ("passage", item.arxiv_id, str(item.page), item.text)


def reciprocal_rank_fusion(
    rankings: list[list[RetrievedItem]], k_const: int = _DEFAULT_K_CONST
) -> list[RetrievedItem]:
    """Fuse ranked lists by summing 1 / (k_const + rank) for each list an item appears in.

    Rank starts at 1 for the best item in each list. Returns one item per distinct passage,
    sorted by fused score, highest first. Ties keep the order in which items first appeared.
    """
    # Concept: the RRF formula. For an item, fused score = sum over lists of 1/(k + rank).
    # An item ranked 1st in one list gets 1/61 ≈ 0.0164. Ranked 1st in BOTH lists, it gets
    # 2/61 ≈ 0.0328, twice as much. So an item that two independent retrievers agree on
    # rises to the top, which is the whole point of hybrid search.
    #
    # Concept: the constant 60. Without k, rank 1 would score 1.0 and rank 2 would score 0.5,
    # a huge gap that lets one retriever's top pick override everything else. Adding k = 60
    # flattens the curve: rank 1 gives 1/61 and rank 2 gives 1/62, so the gap is small and
    # agreement between lists matters more than one lucky first place. 60 is the value from
    # the original RRF paper (Cormack et al., 2009) and works well in practice.
    fused: dict[tuple[str, ...], float] = {}
    # Concept: keep the first copy. We store the item from the first list that contained it,
    # so its fields (text, page, chunk_id) come from a real result. Only the score changes.
    first_copy: dict[tuple[str, ...], RetrievedItem] = {}

    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):  # enumerate from 1: rank 1 is best
            key = _identity(item)
            fused[key] = fused.get(key, 0.0) + 1.0 / (k_const + position)
            first_copy.setdefault(key, item)

    # Concept: stable sort. Python's sort keeps equal elements in their original order.
    # `fused` is built in first-appearance order (dicts keep insertion order), so sorting
    # by score alone breaks ties by first appearance without any extra work.
    ordered = sorted(fused, key=lambda key: fused[key], reverse=True)
    return [first_copy[key].model_copy(update={"score": fused[key]}) for key in ordered]


class HybridRetriever:
    """Runs several retrievers and fuses their results. It satisfies the `Retriever` protocol."""

    def __init__(
        self,
        retrievers: list[Retriever],
        fetch_k: int = 20,
        name: str = "hybrid",
        k_const: int = _DEFAULT_K_CONST,
    ) -> None:
        self._retrievers = retrievers
        # Concept: over-fetch. We ask each retriever for fetch_k items, which is more than
        # the k we finally return. Each retriever can rank the right passage 15th while the
        # other ranks it 2nd. If we asked each for only k = 5, the 15th-place hit would never
        # reach fusion, and fusion can only rescue candidates it was given. A wider pool
        # gives the agreement signal room to work.
        self._fetch_k = fetch_k
        self._k_const = k_const
        # Concept: the name labels this retriever in eval reports, like the others.
        self.name = name

    def retrieve(self, query: str, k: int) -> list[RetrievedItem]:
        """Ask every retriever for fetch_k items, fuse the lists, return the best k."""
        if k <= 0 or not self._retrievers:
            return []
        rankings = [retriever.retrieve(query, self._fetch_k) for retriever in self._retrievers]
        # Concept: slicing after fusion. Fusion gives a full ranking of the candidate pool;
        # we keep only the top k. The eval runner then reads exactly k items, like any other
        # retriever.
        return reciprocal_rank_fusion(rankings, self._k_const)[:k]
