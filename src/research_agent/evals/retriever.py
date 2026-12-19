"""The one contract every retriever must satisfy.

What: `RetrievedItem` (one ranked result) and the `Retriever` protocol (anything with
a name and a `retrieve(query, k)` method). Why: the eval runner must not care whether
results come from a random baseline, a vector index, BM25, a reranker or the full
LangGraph loop. One small contract is what lets Phases 4, 5 and 6 plug into the same
runner and be compared fairly. How it fits: dummies.py and later retrieval/* classes
implement it; runner.py consumes it.
"""

from typing import Protocol

from pydantic import BaseModel, ConfigDict


class RetrievedItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    arxiv_id: str
    page: int  # 1-based
    text: str = ""  # the retrieved passage; used for passage-level matching from Phase 3
    score: float = 0.0
    # Concept: identity. Fusing two ranked lists (Phase 5) must recognise that the vector
    # retriever and the BM25 retriever returned the SAME chunk. arxiv_id and page are not
    # enough (a page holds several chunks), so each item may carry its chunk's id.
    chunk_id: str = ""


# Concept: typing.Protocol is structural typing. A class counts as a Retriever if it has
# these members, with no inheritance needed. That keeps retrievers decoupled from the
# eval code.
class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int) -> list[RetrievedItem]:
        """Return up to k items, best first."""
        ...
