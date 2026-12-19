"""Tests for the vector retrieval layer.

What: checks collection naming, the Qdrant-backed `VectorStore` (create, upsert,
idempotency, search) and `VectorRetriever` (the `Retriever` protocol). Why: these
behaviours are what keep the index honest. A duplicated point would double-count a
passage in evals, and a silently mixed collection would compare vectors from two
different models. How it fits: every test uses an in-memory Qdrant and a tiny fake
embedder, so the suite needs no network, no model download and no Docker.
"""

import pytest
from qdrant_client import QdrantClient

from research_agent.evals.retriever import RetrievedItem, Retriever
from research_agent.retrieval.vector import VectorRetriever, VectorStore, collection_name
from research_agent.schemas import Chunk

DIM = 8


class FakeEmbedder:
    """Deterministic stand-in for a real model: vectors come from character counts.

    Texts that share characters get similar vectors, so the nearest-neighbour tests have
    a clear right answer without loading any model.
    """

    name = "fake-embedder"
    dim = DIM

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        for ch in text:
            vec[ord(ch) % DIM] += 1.0
        return vec

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def make_chunk(index: int, text: str, arxiv_id: str = "2005.11401") -> Chunk:
    """Build a Chunk with every required field filled in."""
    doc_id = f"{arxiv_id}v4"
    return Chunk(
        chunk_id=f"{doc_id}:{index}",
        doc_id=doc_id,
        arxiv_id=arxiv_id,
        arxiv_version=4,
        chunk_index=index,
        page=index + 1,
        section="Introduction",
        text=text,
        # A real content_hash is sha256 of the text; any stable string is enough here.
        content_hash=f"hash-{text}",
        pdf_sha256="pdf-sha",
        parser_version="parse-1",
        chunker_version="chunk-1",
    )


def embed(embedder: FakeEmbedder, chunks: list[Chunk]) -> list[list[float]]:
    return embedder.embed_passages([c.text for c in chunks])


@pytest.fixture
def client() -> QdrantClient:
    # Concept: in-memory Qdrant. Same API as the on-disk and server modes, but nothing is
    # written to disk, so each test starts empty.
    return QdrantClient(":memory:")


def test_collection_name_sanitizes_and_includes_both_parts() -> None:
    name = collection_name("BAAI/bge-small-en-v1.5", "chunk-1")
    assert name == "chunks__BAAI_bge-small-en-v1_5__chunk-1"
    # Both the model and the chunker version must appear, so changing either one changes the name.
    assert "bge-small-en-v1_5" in name
    assert name.endswith("__chunk-1")
    assert collection_name("model-a", "chunk-1") != collection_name("model-a", "chunk-2")


def test_store_creates_collection_once_and_count_matches(client: QdrantClient) -> None:
    embedder = FakeEmbedder()
    store = VectorStore(client, "test_collection", DIM)
    # A second store on the same name must reuse the collection, not fail trying to create it again.
    VectorStore(client, "test_collection", DIM)
    assert client.collection_exists("test_collection")
    assert store.count() == 0

    chunks = [make_chunk(i, f"passage number {i}") for i in range(3)]
    store.upsert(chunks, embed(embedder, chunks))
    assert store.count() == 3


def test_upserting_same_chunks_twice_is_idempotent(client: QdrantClient) -> None:
    embedder = FakeEmbedder()
    store = VectorStore(client, "idempotent", DIM)
    chunks = [make_chunk(i, f"passage number {i}") for i in range(4)]
    vectors = embed(embedder, chunks)

    store.upsert(chunks, vectors)
    store.upsert(chunks, vectors)
    # Same chunk ids and hashes give the same point ids, so the second upsert overwrites.
    assert store.count() == 4


def test_changed_chunk_text_creates_a_new_point(client: QdrantClient) -> None:
    embedder = FakeEmbedder()
    store = VectorStore(client, "changed", DIM)
    original = make_chunk(0, "original text")
    store.upsert([original], embed(embedder, [original]))

    # Same chunk_id but different text: the content_hash differs, so the point id differs.
    edited = original.model_copy(update={"text": "edited text", "content_hash": "hash-edited"})
    store.upsert([edited], embed(embedder, [edited]))

    assert store.count() == 2
    assert VectorStore.point_id(original) != VectorStore.point_id(edited)


def test_upsert_with_mismatched_lengths_raises(client: QdrantClient) -> None:
    store = VectorStore(client, "mismatch", DIM)
    chunks = [make_chunk(0, "one"), make_chunk(1, "two")]
    with pytest.raises(ValueError):
        store.upsert(chunks, [[1.0] * DIM])
    # Nothing should be written when the input is rejected.
    assert store.count() == 0


def test_search_returns_nearest_chunk_first_and_rebuilds_chunk(client: QdrantClient) -> None:
    embedder = FakeEmbedder()
    store = VectorStore(client, "search", DIM)
    chunks = [
        make_chunk(0, "aaaaaaaaaaaaaaaa"),
        make_chunk(1, "zzzzyyyyxxxxwwww"),
        make_chunk(2, "mmmmnnnnoooo"),
    ]
    store.upsert(chunks, embed(embedder, chunks))

    results = store.search(embedder.embed_query("aaaaaaaaaaaaaaaa"), k=3)
    top_chunk, top_score = results[0]
    assert top_chunk == chunks[0]
    assert top_score >= results[1][1] >= results[2][1]


def test_retriever_returns_items_with_right_fields_and_respects_k(client: QdrantClient) -> None:
    embedder = FakeEmbedder()
    store = VectorStore(client, "retriever", DIM)
    chunks = [
        make_chunk(0, "attention is all you need", arxiv_id="1706.03762"),
        make_chunk(1, "retrieval augmented generation", arxiv_id="2005.11401"),
        make_chunk(2, "dense passage retrieval", arxiv_id="2004.04906"),
    ]
    store.upsert(chunks, embed(embedder, chunks))

    retriever = VectorRetriever(embedder, store)
    items = retriever.retrieve("attention is all you need", k=2)

    assert len(items) == 2
    assert all(isinstance(item, RetrievedItem) for item in items)
    best = items[0]
    assert best.arxiv_id == "1706.03762"
    assert best.page == chunks[0].page
    assert best.text == chunks[0].text
    # Results come back best first, so scores never increase down the list.
    assert items[0].score >= items[1].score


def test_retriever_satisfies_retriever_protocol(client: QdrantClient) -> None:
    embedder = FakeEmbedder()
    store = VectorStore(client, "protocol", DIM)
    retriever = VectorRetriever(embedder, store)

    # Structural check: the protocol is satisfied by shape, so both members must exist.
    assert retriever.name == "vector"
    assert callable(retriever.retrieve)
    as_protocol: Retriever = retriever
    assert as_protocol.name == "vector"


def test_retriever_items_carry_the_chunk_id():
    # Fusion in Phase 5 needs to recognise the same chunk coming from two retrievers.
    client = QdrantClient(":memory:")
    store = VectorStore(client, "c", 8)
    chunk = make_chunk(0, "alpha beta gamma")
    store.upsert([chunk], FakeEmbedder().embed_passages([chunk.text]))
    items = VectorRetriever(FakeEmbedder(), store).retrieve("alpha", 1)
    assert items[0].chunk_id == chunk.chunk_id
