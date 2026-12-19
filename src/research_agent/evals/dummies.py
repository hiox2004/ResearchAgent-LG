"""Three fake retrievers with known scores: the sanity checks for the eval itself.

What: `OracleRetriever` returns the gold answers, `EmptyRetriever` returns nothing,
and `RandomRetriever` returns random pages. Why: before a real retriever can be
trusted, the measuring tool must be proven correct. Each dummy has a score we can
predict in advance, so a bug in the metrics shows up immediately. How it fits: they
implement the same `Retriever` protocol as real retrievers, so run_eval() treats
them exactly like a real one.
"""

import random

from research_agent.evals.gold import GoldSet, answer_targets
from research_agent.evals.retriever import RetrievedItem


# Concept: the oracle cheats on purpose. It reads the answer key and returns it. A
# perfect retriever must score 1.0 on every metric. If the oracle scores anything
# less, the metrics code (or the hit rule) is wrong, and no real score can be trusted.
class OracleRetriever:
    name = "oracle"

    def __init__(self, gold: GoldSet) -> None:
        # Concept: a dict keyed by question text turns each lookup into one step
        # instead of a loop over every question.
        self._by_text = {q.question: q for q in gold.questions}

    def retrieve(self, query: str, k: int) -> list[RetrievedItem]:
        question = self._by_text.get(query)
        # Concept: fail loudly. An unknown question returning [] would look like a
        # real zero score and quietly hide a mismatch between the runner and the set.
        if question is None:
            raise KeyError(f"oracle has no gold answer for question {query!r}")
        # Each answer target becomes one retrieved item: its first alternative, with the
        # quote as the text and score 1.0. Returning every alternative would put extra,
        # non-scoring items above later targets and lower nDCG, so the oracle would no
        # longer be perfect. The cut to k mirrors what a real retriever does.
        return [
            RetrievedItem(arxiv_id=t[0].arxiv_id, page=t[0].page, text=t[0].quote, score=1.0)
            for t in answer_targets(question.expected)[:k]
        ]


# Concept: the empty retriever is the opposite check. It finds nothing, so every
# metric must be exactly 0.0. A nonzero score here would mean the metrics reward
# something that was never retrieved.
class EmptyRetriever:
    name = "empty"

    def retrieve(self, query: str, k: int) -> list[RetrievedItem]:
        return []


# Concept: the random retriever is the floor. It picks k pages at random from the
# corpus, so it shows what a retriever scores by luck alone. Any real retriever has to
# beat this number, or it is not adding value.
class RandomRetriever:
    name = "random"

    def __init__(self, candidates: list[tuple[str, int]], seed: int = 0) -> None:
        self._candidates = candidates
        # Concept: a private random.Random(seed) is a generator with its own state. It
        # does not touch the global random module, so other code cannot change the
        # sequence, and the same seed gives the same picks on every run.
        self._rng = random.Random(seed)

    def retrieve(self, query: str, k: int) -> list[RetrievedItem]:
        # Concept: sample draws k distinct items without replacement. That matches the
        # rule that one target can be found only once, and it never asks for more items
        # than exist. min() handles a tiny candidate list.
        picks = self._rng.sample(self._candidates, min(k, len(self._candidates)))
        return [RetrievedItem(arxiv_id=arxiv_id, page=page) for arxiv_id, page in picks]
