"""Tests for the BM25 lexical retriever and the corpus chunk loader.

What: checks that BM25 ranks by shared words, that scores come back best first, that k is
clamped, that stopword-only queries and empty corpora return nothing, and that the chunk
loader reads the JSON Lines files written by build_chunks. Why: these are the behaviours
the eval depends on when it compares BM25 with the vector retriever. How it fits: every
test builds Chunk objects directly and writes tiny files into tmp_path, so the suite needs
no network, no PDFs and no model.
"""

from datetime import UTC, datetime
from pathlib import Path

from research_agent.evals.retriever import Retriever
from research_agent.ingestion.build_chunks import _chunks_dir
from research_agent.provenance.corpus_manifest import CorpusManifest, ManifestEntry
from research_agent.retrieval.bm25 import Bm25Retriever, load_corpus_chunks
from research_agent.schemas import Chunk

SHA = "c" * 64


def _chunk(index: int, text: str, arxiv_id: str = "2001.00001", page: int = 1) -> Chunk:
    """Build a valid Chunk with the fields that do not matter to BM25 filled in."""
    doc_id = f"{arxiv_id}v1"
    return Chunk(
        chunk_id=f"{doc_id}:{index}",
        doc_id=doc_id,
        arxiv_id=arxiv_id,
        arxiv_version=1,
        chunk_index=index,
        page=page,
        section="Body",
        text=text,
        content_hash=f"hash{index}",
        pdf_sha256=SHA,
        parser_version="test",
        chunker_version="test",
    )


# A small corpus where only one chunk contains the rare word "zyxwoquant".
CORPUS = [
    _chunk(0, "Retrieval augmented generation combines a retriever with a language model."),
    _chunk(1, "The zyxwoquant method reduces memory use during fine tuning.", page=2),
    _chunk(2, "Dense embeddings map sentences to vectors for similarity search."),
    _chunk(
        3, "Evaluation uses precision and recall over labelled questions.", arxiv_id="2002.00002"
    ),
]


def test_rare_word_ranks_its_chunk_first() -> None:
    # "zyxwoquant" appears in one chunk only, so its inverse document frequency is high
    # and that chunk must come first.
    results = Bm25Retriever(CORPUS).retrieve("zyxwoquant", k=3)

    assert results
    assert results[0].chunk_id == "2001.00001v1:1"


def test_scores_are_descending_and_positive() -> None:
    results = Bm25Retriever(CORPUS).retrieve("retrieval language model similarity", k=4)

    scores = [item.score for item in results]
    assert len(scores) >= 2
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0 for score in scores)


def test_k_larger_than_corpus_is_clamped() -> None:
    # Asking for 100 results from a 4-chunk corpus must not raise, and cannot return more
    # chunks than exist.
    results = Bm25Retriever(CORPUS).retrieve("retrieval", k=100)

    assert 1 <= len(results) <= len(CORPUS)


def test_stopword_only_query_returns_no_positive_scores() -> None:
    # "the of and" are all stopwords, so no usable term is left. The retriever must return
    # an empty list, not a random ranking of chunks with zero score.
    results = Bm25Retriever(CORPUS).retrieve("the of and", k=3)

    assert results == []


def test_items_carry_chunk_id_arxiv_id_and_page() -> None:
    results = Bm25Retriever(CORPUS).retrieve("zyxwoquant", k=1)

    assert len(results) == 1
    item = results[0]
    assert item.chunk_id == "2001.00001v1:1"
    assert item.arxiv_id == "2001.00001"
    assert item.page == 2
    assert "zyxwoquant" in item.text


def test_empty_corpus_returns_empty_list() -> None:
    assert Bm25Retriever([]).retrieve("anything at all", k=5) == []


def test_retriever_has_name_and_satisfies_protocol() -> None:
    retriever = Bm25Retriever(CORPUS)

    assert retriever.name == "bm25"
    # The protocol is structural: assigning to a Retriever-typed variable is the check
    # that pyright makes, and this runtime test checks the same two members exist.
    typed: Retriever = retriever
    assert isinstance(typed.name, str)
    assert callable(typed.retrieve)

    renamed = Bm25Retriever(CORPUS, name="bm25-custom")
    assert renamed.name == "bm25-custom"


def test_load_corpus_chunks_reads_chunk_files_from_manifest(tmp_path: Path) -> None:
    # Write chunk files in the same format build_chunks uses: one JSON object per line,
    # stored at data_dir/"chunks"/f"{key}.jsonl".
    chunks_dir = _chunks_dir(tmp_path)
    chunks_dir.mkdir(parents=True)
    first = [_chunk(0, "alpha beta gamma"), _chunk(1, "delta epsilon")]
    second = [_chunk(0, "zeta eta theta", arxiv_id="2002.00002")]
    (chunks_dir / "2001.00001v1.jsonl").write_text(
        "".join(chunk.model_dump_json() + "\n" for chunk in first), encoding="utf-8"
    )
    (chunks_dir / "2002.00002v1.jsonl").write_text(
        "".join(chunk.model_dump_json() + "\n" for chunk in second), encoding="utf-8"
    )

    manifest = CorpusManifest(
        snapshot_version="test-snapshot",
        entries={
            "2002.00002v1": ManifestEntry(
                arxiv_id="2002.00002",
                arxiv_version=1,
                published=datetime(2020, 1, 1, tzinfo=UTC),
                pdf_sha256=SHA,
                pdf_path="pdfs/2002.00002v1.pdf",
                fetched_at=datetime(2020, 1, 2, tzinfo=UTC),
                query="seed:test",
            ),
            "2001.00001v1": ManifestEntry(
                arxiv_id="2001.00001",
                arxiv_version=1,
                published=datetime(2020, 1, 1, tzinfo=UTC),
                pdf_sha256=SHA,
                pdf_path="pdfs/2001.00001v1.pdf",
                fetched_at=datetime(2020, 1, 2, tzinfo=UTC),
                query="seed:test",
            ),
        },
    )

    loaded = load_corpus_chunks(tmp_path, manifest)

    # Sorted key order: 2001.00001v1 first (two chunks), then 2002.00002v1 (one chunk).
    assert loaded == first + second
