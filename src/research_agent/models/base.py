"""The contract every embedding model must satisfy.

What: the `Embedder` protocol, a name, a vector size, and two methods. Why: the vector
store and the indexing script must not care which model produced the vectors. Putting the
contract in its own small file lets the real model, a fast fake for tests, and any future
model be swapped freely. The two methods are separate because retrieval models treat the
two sides of a search differently: BGE-style models prepend an instruction to queries but
not to passages, and mixing them up quietly lowers quality. How it fits: models/embeddings.py
implements it; retrieval/vector.py and the indexing script consume it.
"""

from typing import Protocol


class Embedder(Protocol):
    # Recorded in the vector collection's name, so vectors from different models can
    # never be mixed in one index.
    name: str
    dim: int

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed documents to be stored (no query instruction)."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed one search query (with the model's query instruction, if it has one)."""
        ...
