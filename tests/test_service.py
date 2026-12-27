"""Tests for ResearchService: retrieval in, verified evidence out.

What: a fake retriever returns hand-built chunks; the service must build evidence, run the
citation verifier, and report validity. Why: the API and MCP edges trust this shape. How it
fits: offline, no models. The tamper test proves the service reports a bad citation instead of
hiding it.
"""

import hashlib
from datetime import UTC, datetime

from research_agent.evals.retriever import RetrievedItem
from research_agent.provenance.corpus_manifest import CorpusManifest, ManifestEntry
from research_agent.schemas import Chunk
from research_agent.service.core import ResearchService

SHA_PDF = "p" * 64
TEXT = "Retrieval augmented generation mixes search with a language model. It cites sources."


def _chunk(content_hash: str | None = None) -> Chunk:
    return Chunk(
        chunk_id="2005.11401v4:0",
        doc_id="2005.11401v4",
        arxiv_id="2005.11401",
        arxiv_version=4,
        chunk_index=0,
        page=3,
        section="Intro",
        text=TEXT,
        content_hash=content_hash or hashlib.sha256(TEXT.encode()).hexdigest(),
        pdf_sha256=SHA_PDF,
        parser_version="p1",
        chunker_version="c1",
    )


def _manifest() -> CorpusManifest:
    m = CorpusManifest(snapshot_version="t")
    m.add(
        ManifestEntry(
            arxiv_id="2005.11401",
            arxiv_version=4,
            published=datetime(2020, 5, 22, tzinfo=UTC),
            pdf_sha256=SHA_PDF,
            pdf_path="pdfs/x.pdf",
            fetched_at=datetime(2026, 1, 1, tzinfo=UTC),
            query="seed:rag",
        )
    )
    return m


class _FakeRetriever:
    name = "fake"

    def retrieve(self, query: str, k: int) -> list[RetrievedItem]:
        return [
            RetrievedItem(
                arxiv_id="2005.11401", page=3, text=TEXT, score=1.0, chunk_id="2005.11401v4:0"
            )
        ][:k]


def test_search_returns_verified_evidence() -> None:
    chunk = _chunk()
    svc = ResearchService(_FakeRetriever(), {chunk.chunk_id: chunk}, _manifest())
    result = svc.search("what is retrieval augmented generation?", k=5, request_id="r1")
    assert result.request_id == "r1"
    assert len(result.results) == 1
    assert result.results[0].valid
    assert result.results[0].evidence.quote in TEXT
    assert result.citation_validity == 1.0


def test_tampered_chunk_hash_is_reported_not_hidden() -> None:
    bad = _chunk(content_hash="0" * 64)
    svc = ResearchService(_FakeRetriever(), {bad.chunk_id: bad}, _manifest())
    result = svc.search("retrieval", k=5)
    assert not result.results[0].valid
    assert result.citation_validity == 0.0


def test_unknown_chunk_is_skipped_and_empty_validity_is_one() -> None:
    svc = ResearchService(_FakeRetriever(), {}, _manifest())
    result = svc.search("retrieval", k=5)
    assert result.results == []
    assert result.citation_validity == 1.0


def test_list_papers() -> None:
    svc = ResearchService(_FakeRetriever(), {}, _manifest())
    papers = svc.list_papers()
    assert [p.arxiv_id for p in papers] == ["2005.11401"]
    assert papers[0].url.endswith("2005.11401v4")


def test_service_uses_the_page_check_when_given() -> None:
    chunk = _chunk()
    calls: list[str] = []

    def quote_ok(arxiv_id: str, page: int, quote: str) -> bool:
        calls.append(quote)
        return True

    svc = ResearchService(_FakeRetriever(), {chunk.chunk_id: chunk}, _manifest(), quote_ok=quote_ok)
    result = svc.search("retrieval augmented generation", k=5, request_id="r2")
    assert calls
    assert result.results[0].evidence.quote in TEXT
