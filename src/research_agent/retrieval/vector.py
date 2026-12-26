"""Vector retrieval: store chunk embeddings in Qdrant and search them.

What: `collection_name` builds a versioned collection name, `make_client` opens Qdrant
(embedded on disk or a server), `VectorStore` writes and searches chunk vectors, and
`VectorRetriever` wraps the store so it satisfies the `Retriever` protocol the eval
runner expects. Why: dense retrieval finds passages that mean the same thing as the
question even when the words differ, and keeping it behind the same `Retriever`
contract lets it be compared fairly with BM25 and other baselines. How it fits: the
indexing script embeds chunks with an `Embedder` and calls `VectorStore.upsert`; the
eval runner calls `VectorRetriever.retrieve`. Nothing in this file knows which model
produced the vectors, only their size.
"""

import uuid

from qdrant_client import QdrantClient, models

from research_agent.config import settings
from research_agent.evals.retriever import RetrievedItem
from research_agent.models.base import Embedder
from research_agent.schemas import Chunk

# Concept: batching. Sending thousands of points in one request can exceed the server's
# request size limit and makes a failure hard to locate. Sending fixed-size batches keeps
# each request small, and a failed batch names a small range of chunks.
_UPSERT_BATCH = 256


# Concept: versioned collections. A Qdrant collection is a named index with one vector
# size and one distance metric. Putting the embedding model and the chunker version in
# its name means changing either one creates a NEW, empty collection. Old vectors can
# never be silently mixed with new ones, and a clean re-index is the only way forward.
# See Doc/PLAN.md section 4.2.
def collection_name(embedding_model: str, chunker_version: str) -> str:
    """Build a collection name such as 'chunks__BAAI_bge-small-en-v1_5__chunk-1'."""
    # Concept: sanitizing. Qdrant collection names must be simple identifiers, but model
    # names contain '/' and '.' (e.g. "BAAI/bge-small-en-v1.5"). Every character outside
    # [A-Za-z0-9_-] becomes "_", so the name is always valid and still readable.
    raw = f"chunks__{embedding_model}__{chunker_version}"
    return "".join(ch if (ch.isascii() and (ch.isalnum() or ch in "_-")) else "_" for ch in raw)


# Concept: one client, two deployments. QdrantClient has the same methods whether it talks
# to a server over HTTP or stores files in a local folder. "Embedded" mode needs no
# Docker and works in tests and on a laptop. "Server" mode (docker-compose.yml) is the
# same code pointed at a running Qdrant, which is what a shared or production setup uses.
def live_collection_name(embedding_model: str, chunker_version: str) -> str:
    """Collection for the LIVE corpus, e.g. 'live__BAAI_bge-small-en-v1_5__chunk-2'.

    Concept: separate collections keep the live corpus out of the frozen eval index (ADR 001),
    so a search over live papers can never change an eval number and vice versa.
    """
    frozen = collection_name(embedding_model, chunker_version)
    return "live__" + frozen.removeprefix("chunks__")


# Concept: one embedded client per process. Embedded Qdrant locks its folder, so a second
# QdrantClient(path=...) in the same process fails with "already accessed by another instance".
# A server that offers both frozen and live search needs to share one client; a cache keyed by
# path does that. Server mode (QDRANT_URL) has no such lock and is not cached.
_EMBEDDED_CLIENTS: dict[str, QdrantClient] = {}


def make_client() -> QdrantClient:
    """Open Qdrant at settings.qdrant_url if set, otherwise an embedded store on disk."""
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)
    path = str(settings.data_dir / "qdrant")
    if path not in _EMBEDDED_CLIENTS:
        _EMBEDDED_CLIENTS[path] = QdrantClient(path=path)
    return _EMBEDDED_CLIENTS[path]


class VectorStore:
    """One Qdrant collection of chunk vectors, plus the payloads needed to cite them."""

    def __init__(self, client: QdrantClient, name: str, dim: int) -> None:
        self._client = client
        self.name = name
        # Concept: create once. Creating a collection that already exists is an error, so
        # we check first. This makes building a store safe to repeat on every run.
        if not client.collection_exists(name):
            client.create_collection(
                collection_name=name,
                # Concept: cosine distance. It compares the direction of two vectors, not
                # their length, which is the usual choice for sentence embeddings.
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )

    @staticmethod
    def point_id(chunk: Chunk) -> str:
        """A deterministic UUID for this chunk's current text."""
        # Concept: deterministic ids. uuid5 hashes a fixed name, so the same chunk always
        # gets the same id. Upserting it again overwrites the same point, which makes
        # indexing idempotent: running it twice leaves the same data. Including the
        # content_hash means a changed text gets a NEW id, so the old vector is not
        # overwritten in place and the change is visible as a new point.
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id + ":" + chunk.content_hash))

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Store one vector per chunk, with the chunk itself as the payload."""
        # Concept: fail loudly. zip() would silently drop the extra items when the lengths
        # differ, which would store chunks with the wrong vectors. Checking first is safer.
        if len(chunks) != len(vectors):
            raise ValueError(f"got {len(chunks)} chunks but {len(vectors)} vectors")

        points = [
            models.PointStruct(
                id=self.point_id(chunk),
                vector=vector,
                # Concept: payload. The whole Chunk is stored next to its vector, so a search
                # returns the exact text, page and hashes needed for citation, with no second
                # lookup. mode="json" converts the model to plain JSON-safe types, which is
                # the form Qdrant stores and the only form we can rebuild a Chunk from.
                payload=chunk.model_dump(mode="json"),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(points), _UPSERT_BATCH):
            self._client.upsert(
                collection_name=self.name,
                points=points[start : start + _UPSERT_BATCH],
            )

    def count(self) -> int:
        """Number of points stored. exact=True counts precisely instead of estimating."""
        return self._client.count(collection_name=self.name, exact=True).count

    def search(self, vector: list[float], k: int) -> list[tuple[Chunk, float]]:
        """Return the k nearest chunks to vector, best first, with their similarity scores."""
        response = self._client.query_points(
            collection_name=self.name,
            query=vector,
            limit=k,
            with_payload=True,
        )
        # Concept: rebuilding the model. The payload is plain JSON; Chunk(**payload) checks
        # every field again, so a corrupted payload fails here instead of reaching a user.
        # model_validate takes a plain dict, which is what pyright can check; the ** form
        # would not, because the payload type is an open mapping.
        return [(Chunk.model_validate(point.payload), point.score) for point in response.points]


class VectorRetriever:
    """Adapts a VectorStore and an Embedder to the `Retriever` protocol."""

    def __init__(self, embedder: Embedder, store: VectorStore, name: str = "vector") -> None:
        self._embedder = embedder
        self._store = store
        # Concept: the name labels this retriever in eval reports, so results from
        # different retrievers can be told apart in one table.
        self.name = name

    def retrieve(self, query: str, k: int) -> list[RetrievedItem]:
        """Embed the query as a query (not a passage), then return the k best chunks."""
        # Concept: asymmetric embeddings. Query and passage embeddings are different calls
        # (embed_query vs embed_passages) because many models expect an instruction on
        # the query side only. Using the right one keeps the similarity scores meaningful.
        vector = self._embedder.embed_query(query)
        return [
            RetrievedItem(
                arxiv_id=chunk.arxiv_id,
                page=chunk.page,
                text=chunk.text,
                score=score,
                chunk_id=chunk.chunk_id,
            )
            for chunk, score in self._store.search(vector, k)
        ]
