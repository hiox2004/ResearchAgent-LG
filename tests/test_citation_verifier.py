"""Tests for research_agent.provenance.citation_verifier.

What this checks: a correct citation passes; each failure code fires for exactly the
fault it names; several faults in one citation are all reported; a tampered quote is
caught; the chunk lookup reads the stored corpus.
Why it matters: this is the test that the "every citation is checkable" promise is real.
A verifier that accepts a bad citation would let a made-up quote reach the answer.
How: hand-built tiny Chunk, Evidence and CorpusManifest objects, so no network and no
real PDFs are needed. The one file-based test writes chunks into tmp_path.
"""

import hashlib
from datetime import UTC, datetime
from pathlib import Path

from research_agent.provenance.citation_verifier import (
    CitationCheck,
    load_chunks_by_id,
    verify_evidence,
    verify_pack,
)
from research_agent.provenance.corpus_manifest import CorpusManifest, ManifestEntry
from research_agent.schemas import Chunk, Evidence, EvidencePack

PDF_SHA = "p" * 64
TEXT = "Retrieval-augmented generation combines a retriever with a generator."
QUOTE = "combines a retriever with a generator"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_chunk(text: str = TEXT, page: int = 3) -> Chunk:
    return Chunk(
        chunk_id="2005.11401v4:0",
        doc_id="2005.11401v4",
        arxiv_id="2005.11401",
        arxiv_version=4,
        chunk_index=0,
        page=page,
        section="Introduction",
        text=text,
        content_hash=_sha(text),
        pdf_sha256=PDF_SHA,
        parser_version="p1",
        chunker_version="c1",
    )


def make_evidence(chunk: Chunk, **overrides: object) -> Evidence:
    """Build a correct Evidence for chunk; overrides break one field at a time."""
    fields: dict[str, object] = {
        "chunk_id": chunk.chunk_id,
        "arxiv_id": chunk.arxiv_id,
        "arxiv_version": chunk.arxiv_version,
        "page": chunk.page,
        "section": chunk.section,
        "quote": QUOTE,
        "chunk_content_hash": _sha(chunk.text),
        "pdf_sha256": PDF_SHA,
    }
    fields.update(overrides)
    return Evidence(**fields)  # type: ignore[arg-type]


def make_manifest(pdf_sha: str = PDF_SHA) -> CorpusManifest:
    manifest = CorpusManifest(snapshot_version="test-snapshot")
    manifest.add(
        ManifestEntry(
            arxiv_id="2005.11401",
            arxiv_version=4,
            published=datetime(2020, 5, 22, tzinfo=UTC),
            pdf_sha256=pdf_sha,
            pdf_path="pdfs/2005.11401v4.pdf",
            fetched_at=datetime(2026, 1, 1, tzinfo=UTC),
            query="seed:rag",
        )
    )
    return manifest


def run(evidence: Evidence, chunk: Chunk | None = None) -> CitationCheck:
    chunk = chunk or make_chunk()
    return verify_evidence(evidence, {chunk.chunk_id: chunk}, make_manifest())


def test_valid_citation_passes() -> None:
    chunk = make_chunk()
    check = run(make_evidence(chunk), chunk)
    assert check == CitationCheck(chunk_id=chunk.chunk_id, valid=True, failures=[])


def test_chunk_missing() -> None:
    chunk = make_chunk()
    # The lookup table is empty, so the evidence names a chunk we do not have.
    check = verify_evidence(make_evidence(chunk), {}, make_manifest())
    assert check.valid is False
    # Stop-early rule: with no chunk, only this code is reported.
    assert check.failures == ["chunk_missing"]


def test_identity_mismatch_on_page() -> None:
    chunk = make_chunk(page=3)
    check = run(make_evidence(chunk, page=4), chunk)
    assert check.failures == ["identity_mismatch"]


def test_identity_mismatch_on_version() -> None:
    chunk = make_chunk()
    check = run(make_evidence(chunk, arxiv_version=3), chunk)
    assert "identity_mismatch" in check.failures


def test_quote_not_in_chunk_when_quote_is_invented() -> None:
    chunk = make_chunk()
    check = run(make_evidence(chunk, quote="the model uses a transformer decoder"), chunk)
    assert check.failures == ["quote_not_in_chunk"]


def test_empty_quote_is_a_failure() -> None:
    chunk = make_chunk()
    check = run(make_evidence(chunk, quote=""), chunk)
    assert check.failures == ["quote_not_in_chunk"]


def test_tolerant_quote_matches_ligature_and_line_break_hyphen() -> None:
    # Concept: the quote check is tolerant on purpose. A quote copied from a PDF has a
    # ligature "ﬁ" and a hyphen at a line end, yet it is still the same words.
    text = "The ﬁrst method is a retrieval-\naugmented generator for open questions."
    chunk = make_chunk(text=text)
    quote = "the first method is a retrieval-augmented generator"
    check = run(make_evidence(chunk, quote=quote), chunk)
    assert check.valid is True


def test_tampered_quote_is_caught() -> None:
    # One word changed in a real quote: the citation must fail, not be quietly fixed.
    chunk = make_chunk()
    tampered = QUOTE.replace("retriever", "searcher")
    check = run(make_evidence(chunk, quote=tampered), chunk)
    assert check.failures == ["quote_not_in_chunk"]


def test_chunk_hash_mismatch_when_evidence_hash_is_wrong() -> None:
    chunk = make_chunk()
    check = run(make_evidence(chunk, chunk_content_hash="0" * 64), chunk)
    assert check.failures == ["chunk_hash_mismatch"]


def test_chunk_hash_mismatch_when_stored_hash_is_stale() -> None:
    # The evidence agrees with the text, but the chunk's own stored hash is out of date.
    # Concept: two hashes, two checks. Either side disagreeing is a fault.
    chunk = make_chunk()
    stale = chunk.model_copy(update={"content_hash": "9" * 64})
    check = run(make_evidence(chunk), stale)
    assert check.failures == ["chunk_hash_mismatch"]


def test_pdf_hash_mismatch_against_manifest() -> None:
    chunk = make_chunk()
    # The evidence and chunk agree with each other, but the manifest records other bytes.
    manifest = make_manifest(pdf_sha="q" * 64)
    check = verify_evidence(make_evidence(chunk), {chunk.chunk_id: chunk}, manifest)
    assert check.failures == ["pdf_hash_mismatch"]


def test_pdf_hash_mismatch_against_chunk() -> None:
    chunk = make_chunk()
    check = run(make_evidence(chunk, pdf_sha256="z" * 64), chunk)
    assert "pdf_hash_mismatch" in check.failures


def test_pdf_not_in_manifest() -> None:
    chunk = make_chunk()
    empty = CorpusManifest(snapshot_version="test-snapshot")
    check = verify_evidence(make_evidence(chunk), {chunk.chunk_id: chunk}, empty)
    assert check.failures == ["pdf_not_in_manifest"]


def test_several_failures_are_all_reported() -> None:
    # Concept: collect, do not stop. A citation wrong in four ways shows all four codes.
    chunk = make_chunk(page=3)
    bad = make_evidence(
        chunk,
        page=9,  # identity_mismatch
        quote="a sentence that is not there at all",  # quote_not_in_chunk
        chunk_content_hash="0" * 64,  # chunk_hash_mismatch
        pdf_sha256="z" * 64,  # pdf_hash_mismatch
    )
    check = run(bad, chunk)
    assert check.valid is False
    assert check.failures == [
        "identity_mismatch",
        "quote_not_in_chunk",
        "chunk_hash_mismatch",
        "pdf_hash_mismatch",
    ]


def test_verify_pack_returns_one_check_per_evidence() -> None:
    chunk = make_chunk()
    pack = EvidencePack(
        request_id="r1",
        question="What does RAG combine?",
        evidence=[make_evidence(chunk), make_evidence(chunk, quote="")],
    )
    checks = verify_pack(pack, {chunk.chunk_id: chunk}, make_manifest())
    assert [c.valid for c in checks] == [True, False]


def test_load_chunks_by_id_reads_stored_corpus(tmp_path: Path) -> None:
    # Write one paper's chunks the way build_chunks does, then load them back by id.
    from research_agent.ingestion.build_chunks import _store_chunks

    chunk = make_chunk()
    manifest = make_manifest()
    entry = manifest.get("2005.11401v4")
    assert entry is not None
    _store_chunks(tmp_path, entry, [chunk])

    by_id = load_chunks_by_id(tmp_path, manifest)
    assert by_id == {chunk.chunk_id: chunk}
