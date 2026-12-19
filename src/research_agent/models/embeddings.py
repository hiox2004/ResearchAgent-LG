"""Embedding models: turn text into vectors that a vector store can search.

What: `FastEmbedder` wraps a real ONNX text-embedding model from the `fastembed`
library (by default BAAI/bge-small-en-v1.5, 384 numbers per text), and `HashEmbedder`
is a deterministic fake that needs no model at all. Both satisfy the `Embedder`
protocol in models/base.py. Why: the rest of the system only needs "text in, vector
out", so the real model can be swapped for a fake in tests without touching the
indexing or retrieval code. How it fits: the indexing script calls `embed_passages`
on chunk texts, the retriever calls `embed_query` on the user's question, and the
vector store keeps the `name` and `dim` so vectors from different models are never mixed.
"""

import hashlib
import math
from typing import Any

from fastembed import TextEmbedding

# Concept: the BGE query instruction. The BGE authors trained the model with this short
# sentence in front of the QUERY (never in front of documents) for search tasks. We measured
# that fastembed 0.10.0 does NOT add it: query_embed() and passage_embed() return the same
# vector for the same text. So the instruction is an explicit, optional setting here, and the
# eval decides whether it helps (see the "vector" vs "vector+instruction" runs).
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# The default model. BGE-small is small (fast on a laptop CPU), good at English
# scientific text, and produces 384-dimensional vectors.
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class FastEmbedder:
    """A real embedding model, run locally on CPU through ONNX (no API key, no network
    calls after the first download).

    Concept: lazy loading. Creating a `TextEmbedding` reads a model file of tens of
    megabytes, and the first run downloads it (about 20 seconds). Doing that in
    `__init__` would make every import and every object creation slow, even when no
    embedding is ever needed. So the constructor only stores the name, and the model is
    loaded the first time it is actually used, then cached on the instance.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 64,
        query_instruction: str = "",
    ) -> None:
        # Text put in front of every query before embedding. Empty by default, because
        # eval-driven development says a setting earns its place only after it is measured.
        self.query_instruction = query_instruction
        # The `name` is written into the vector collection's name by the store, so
        # vectors from different models can never share one index.
        self.name = model_name
        # Concept: batching. Running the model on 64 texts at once is much faster than
        # running it 64 times, because the ONNX runtime amortizes its overhead. Too big a
        # batch uses a lot of memory, so the value is a tunable knob.
        self.batch_size = batch_size
        # Look up the dimension from the catalogue of supported models. This does NOT
        # load the model, so it stays cheap. An unknown name fails here, early, instead
        # of much later during the first embedding call.
        self.dim = _lookup_dim(model_name)
        # Not loaded yet. The first call to `_model()` fills this in.
        self._loaded: TextEmbedding | None = None

    def _model(self) -> TextEmbedding:
        """Return the loaded model, loading it on first use and caching it."""
        if self._loaded is None:
            self._loaded = TextEmbedding(self.name)
        return self._loaded

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed documents that will be stored in the index.

        Concept: passages and queries can be embedded differently. BGE-style models were
        trained with a short instruction in front of the query, and not in front of the
        documents. Keeping two methods means the instruction can be applied to queries
        only, and getting it wrong lowers retrieval quality without raising any error.
        """
        if not texts:
            # Nothing to embed: return early and never pay the cost of loading the model.
            return []
        vectors: list[list[float]] = []
        # Walk the input in slices of batch_size. range(start, stop, step) yields
        # 0, 64, 128, ... and each slice is one batch.
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            # passage_embed returns a generator of numpy arrays, one per text.
            for array in self._model().passage_embed(batch):
                vectors.append(_to_plain_floats(array))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed one search question, prefixed with query_instruction if one is set."""
        # query_embed returns a generator, so we take its first (and only) item. We add the
        # instruction ourselves because fastembed does not (measured, see above).
        array = next(iter(self._model().query_embed([self.query_instruction + text])))
        return _to_plain_floats(array)


class HashEmbedder:
    """A deterministic fake embedder for tests and offline dry runs.

    Why a fake is useful: it is fast, needs no download and no network, and always gives
    the same output for the same input. A test that checks the indexing pipeline can run
    in milliseconds and will not flake because a model changed its mind. It is NOT a real
    model: it knows nothing about meaning, only about exact text.

    Concept: a hash as a fingerprint. sha256 of the lowercase text gives 32 bytes that look
    random but are fixed for a given input. Turning those bytes into numbers gives a vector
    that is stable across runs, and different texts almost surely get different vectors.
    """

    def __init__(self, dim: int = 32) -> None:
        self.name = "hash-embedder"
        self.dim = dim

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        # A fake has no query instruction, so queries and passages embed identically.
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        # Concept: case-insensitive input. Lowercasing before hashing means "Attention"
        # and "attention" get the same vector, which matches how the real model treats
        # them for most purposes.
        digest = hashlib.sha256(text.lower().encode("utf-8")).digest()
        # Concept: extending a digest. One sha256 gives 32 bytes, so for a bigger dim we
        # hash the previous digest again to get fresh bytes until we have enough numbers.
        raw: list[float] = []
        block = digest
        while len(raw) < self.dim:
            raw.extend(byte - 127.5 for byte in block)  # centre bytes around zero
            block = hashlib.sha256(block).digest()
        values = raw[: self.dim]
        # Concept: L2 normalization. We divide by the vector's length so every vector has
        # length 1. Then cosine similarity is just a dot product, and a long text cannot
        # look "bigger" than a short one. (The zero vector is impossible here in practice,
        # but the guard keeps the division safe.)
        length = math.sqrt(sum(v * v for v in values)) or 1.0
        return [v / length for v in values]


def _lookup_dim(model_name: str) -> int:
    """Find a model's vector size in fastembed's catalogue, without loading the model."""
    # list_supported_models() reads a static catalogue of dicts with "model" and "dim".
    for entry in TextEmbedding.list_supported_models():
        if entry["model"] == model_name:
            return int(entry["dim"])
    raise ValueError(f"unknown embedding model: {model_name!r}")


def _to_plain_floats(array: Any) -> list[float]:
    """Convert a numpy array to a plain Python list of floats.

    Concept: why plain lists. Numpy arrays are fast for maths but they are not JSON
    serializable, and they can surprise callers (a bool test on an array of length
    greater than one raises an error). The rest of the code, and the vector store's
    client, expect plain lists of floats, so we convert at the boundary, once.
    """
    return [float(x) for x in array.tolist()]
