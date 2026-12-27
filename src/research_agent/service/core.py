"""ResearchService: question in, verified evidence pack out.

What: wraps a Retriever, the chunk index and the corpus manifest. `search()` retrieves, builds an
EvidencePack (verbatim quotes with hashes), and runs the citation verifier on it before returning,
so every response says whether its own citations check out.

Why: Phase 8 (HTTP) and Phase 9 (MCP) must return the same thing. Keeping the logic here, with
no web or protocol code, makes it testable offline with a fake retriever and keeps the edges thin.

How it fits: retrieval/ finds chunks, graph/evidence.py builds the pack, provenance/
citation_verifier.py checks it. This module only wires them. It never calls an LLM: the system
returns evidence, not a generated answer, so there is nothing that can hallucinate a citation.
"""

from __future__ import annotations

from collections.abc import Callable
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from research_agent.evals.retriever import Retriever
from research_agent.graph.evidence import build_evidence_pack
from research_agent.provenance.citation_verifier import CitationCheck, verify_pack
from research_agent.provenance.corpus_manifest import CorpusManifest
from research_agent.schemas import Chunk, Evidence


class VerifiedEvidence(BaseModel):
    """One piece of evidence plus the verdict of the citation verifier on it."""

    model_config = ConfigDict(frozen=True)

    evidence: Evidence
    valid: bool
    failures: list[str]


class SearchResult(BaseModel):
    """The response shape shared by the API and the MCP tool."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    question: str
    results: list[VerifiedEvidence]
    # Concept: a self-reported quality number. 1.0 means every citation re-verified against
    # the stored chunk and the PDF hash; anything lower means do not trust the failing rows.
    citation_validity: float


class PaperInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    arxiv_id: str
    arxiv_version: int
    published: str
    url: str


class ResearchService:
    def __init__(
        self,
        retriever: Retriever,
        chunks_by_id: dict[str, Chunk],
        manifest: CorpusManifest,
        quote_ok: Callable[[str, int, str], bool] | None = None,
    ) -> None:
        self._retriever = retriever
        self._chunks = chunks_by_id
        self._manifest = manifest
        # Concept: an optional page check (arxiv_id, page, quote) -> bool. When set, quotes are
        # chosen among candidates that really appear on the PDF page, so what search returns
        # also passes the research gate.
        self._quote_ok = quote_ok

    def search(self, question: str, k: int = 5, request_id: str | None = None) -> SearchResult:
        """Retrieve top-k chunks and return them as verified, quotable evidence."""
        rid = request_id or uuid4().hex
        kept = self._retriever.retrieve(question, k)
        pack = build_evidence_pack(
            rid, question, kept, self._chunks, self._manifest, quote_ok=self._quote_ok
        )
        checks: list[CitationCheck] = verify_pack(pack, self._chunks, self._manifest)
        rows = [
            VerifiedEvidence(evidence=e, valid=c.valid, failures=list(c.failures))
            for e, c in zip(pack.evidence, checks, strict=True)
        ]
        validity = (sum(r.valid for r in rows) / len(rows)) if rows else 1.0
        return SearchResult(
            request_id=rid, question=question, results=rows, citation_validity=validity
        )

    def list_papers(self) -> list[PaperInfo]:
        """Every paper in the corpus, sorted by key (stable output)."""
        out: list[PaperInfo] = []
        for key in sorted(self._manifest.entries):
            e = self._manifest.entries[key]
            out.append(
                PaperInfo(
                    arxiv_id=e.arxiv_id,
                    arxiv_version=e.arxiv_version,
                    published=e.published.date().isoformat(),
                    url=f"https://arxiv.org/abs/{e.arxiv_id}v{e.arxiv_version}",
                )
            )
        return out
