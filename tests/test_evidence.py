"""Tests for build_evidence_pack() and select_quote().

What: checks that every quote is a verbatim slice of its chunk text, that the sentence with
the most question words is chosen, that the chunk start is the fallback, that unknown or
missing chunk ids are skipped, that order is kept, and that paper facts come from the
manifest. Why: an Evidence record is a checkable claim, so a quote that is not an exact
substring of its chunk would make the whole citation trail meaningless. How it fits: every
object here is hand-built and tiny; no network, no PDFs, no model.
"""

from datetime import UTC, datetime

from research_agent.evals.retriever import RetrievedItem
from research_agent.graph.evidence import build_evidence_pack, select_quote
from research_agent.provenance.corpus_manifest import CorpusManifest, ManifestEntry
from research_agent.schemas import Chunk

SHA_PDF = "p" * 64
SHA_CHUNK = "c" * 64


def _chunk(
    chunk_id: str = "2005.11401v4:0",
    text: str = "First sentence. Second sentence about retrieval. Third one.",
    arxiv_id: str = "2005.11401",
    arxiv_version: int = 4,
) -> Chunk:
    """A valid Chunk; only the fields the evidence builder reads matter here."""
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"{arxiv_id}v{arxiv_version}",
        arxiv_id=arxiv_id,
        arxiv_version=arxiv_version,
        chunk_index=0,
        page=3,
        section="Method",
        text=text,
        content_hash=SHA_CHUNK,
        pdf_sha256=SHA_PDF,
        parser_version="p1",
        chunker_version="c1",
    )


def _manifest(arxiv_id: str = "2005.11401", version: int = 4) -> CorpusManifest:
    """A manifest holding one entry whose published date is 2020-05-22."""
    manifest = CorpusManifest(snapshot_version="test-snap")
    manifest.add(
        ManifestEntry(
            arxiv_id=arxiv_id,
            arxiv_version=version,
            published=datetime(2020, 5, 22, 10, 0, tzinfo=UTC),
            pdf_sha256=SHA_PDF,
            pdf_path=f"pdfs/{arxiv_id}v{version}.pdf",
            fetched_at=datetime(2026, 1, 1, tzinfo=UTC),
            query="seed:rag",
        )
    )
    return manifest


def test_quote_is_a_verbatim_slice_of_chunk_text() -> None:
    # Concept: the core guarantee. The quote must be found, unchanged, inside the chunk.
    text = "Dogs bark loudly. Cats purr softly. Fish swim in water. Birds fly high."
    for question in ["cats purring", "fish water", "nothing matches here", ""]:
        quote = select_quote(text, question, max_quote_chars=40)
        assert quote in text
        assert len(quote) <= 40


def test_best_matching_sentence_is_selected() -> None:
    text = "Dogs bark loudly. Cats purr softly. Fish swim in water."
    quote = select_quote(text, "How do cats purr?", max_quote_chars=25)
    assert quote == "Cats purr softly."


def test_consecutive_run_is_used_when_it_fits() -> None:
    # Each question word sits in a different neighbouring sentence, so only the pair of
    # sentences covers the whole question and the quote must span both.
    text = "Alpha is small. Beta starts here. Gamma follows there. Delta is far."
    quote = select_quote(text, "beta gamma", max_quote_chars=60)
    assert quote == "Beta starts here. Gamma follows there."


def test_fallback_to_chunk_start_when_nothing_overlaps() -> None:
    text = "Opening words here. Second part. Third part."
    quote = select_quote(text, "zebra quantum", max_quote_chars=40)
    assert quote == "Opening words here. Second part."


def test_overlong_first_sentence_is_cut_to_limit_and_stays_verbatim() -> None:
    text = "x" * 50 + ". Short."
    quote = select_quote(text, "nothing", max_quote_chars=20)
    assert quote == "x" * 20
    assert quote in text


def test_empty_text_gives_empty_quote() -> None:
    assert select_quote("", "anything") == ""


def test_build_pack_fills_fields_from_chunk_and_manifest() -> None:
    chunk = _chunk()
    kept = [RetrievedItem(arxiv_id="2005.11401", page=3, chunk_id=chunk.chunk_id)]
    pack = build_evidence_pack("req-1", "retrieval?", kept, {chunk.chunk_id: chunk}, _manifest())

    assert pack.request_id == "req-1"
    assert pack.question == "retrieval?"
    assert len(pack.evidence) == 1
    ev = pack.evidence[0]
    assert ev.quote == "Second sentence about retrieval."
    assert ev.quote in chunk.text  # verbatim, asserted explicitly
    assert ev.chunk_id == chunk.chunk_id
    assert ev.arxiv_id == "2005.11401"
    assert ev.arxiv_version == 4
    assert ev.page == 3
    assert ev.section == "Method"
    assert ev.chunk_content_hash == SHA_CHUNK
    assert ev.pdf_sha256 == SHA_PDF
    assert ev.published == "2020-05-22"
    assert ev.url == "https://arxiv.org/abs/2005.11401v4"


def test_unknown_or_missing_chunk_ids_are_skipped_silently() -> None:
    chunk = _chunk()
    kept = [
        RetrievedItem(arxiv_id="2005.11401", page=3, chunk_id=""),
        RetrievedItem(arxiv_id="2005.11401", page=3, chunk_id="nope:9"),
        RetrievedItem(arxiv_id="2005.11401", page=3, chunk_id=chunk.chunk_id),
    ]
    pack = build_evidence_pack("r", "q", kept, {chunk.chunk_id: chunk}, _manifest())
    assert [e.chunk_id for e in pack.evidence] == [chunk.chunk_id]


def test_order_of_kept_items_is_preserved() -> None:
    a = _chunk(chunk_id="2005.11401v4:0", text="Alpha text here.")
    b = _chunk(chunk_id="2005.11401v4:1", text="Beta text here.")
    kept = [
        RetrievedItem(arxiv_id="2005.11401", page=3, chunk_id=b.chunk_id),
        RetrievedItem(arxiv_id="2005.11401", page=3, chunk_id=a.chunk_id),
    ]
    pack = build_evidence_pack("r", "q", kept, {a.chunk_id: a, b.chunk_id: b}, _manifest())
    assert [e.chunk_id for e in pack.evidence] == [b.chunk_id, a.chunk_id]


def test_missing_manifest_entry_leaves_published_and_url_empty() -> None:
    chunk = _chunk()
    kept = [RetrievedItem(arxiv_id="2005.11401", page=3, chunk_id=chunk.chunk_id)]
    empty = CorpusManifest(snapshot_version="test-snap")
    pack = build_evidence_pack("r", "q", kept, {chunk.chunk_id: chunk}, empty)
    ev = pack.evidence[0]
    assert ev.published == ""
    assert ev.url == ""
    # The quote and the hashes come from the chunk, so they are still set.
    assert ev.quote in chunk.text
    assert ev.pdf_sha256 == SHA_PDF


def test_empty_kept_gives_empty_pack() -> None:
    pack = build_evidence_pack("r", "q", [], {}, _manifest())
    assert pack.evidence == []


# --- page-checked quote selection (review fix: search must not return quotes the gate rejects) ---


def test_select_quote_with_accept_skips_a_candidate_the_page_check_rejects() -> None:
    text = "Alpha retrieval beats beta. Gamma retrieval also helps. Delta is unrelated."
    unchecked = select_quote(text, "retrieval")
    # Reject the unchecked best pick; the next best candidate that passes must be returned.
    chosen = select_quote(text, "retrieval", accept=lambda q: q != unchecked)
    assert chosen != unchecked
    assert chosen in text
    assert "retrieval" in chosen


def test_select_quote_with_accept_always_false_falls_back_to_the_unchecked_pick() -> None:
    text = "Alpha retrieval beats beta. Gamma retrieval also helps."
    assert select_quote(text, "retrieval", accept=lambda q: False) == select_quote(
        text, "retrieval"
    )


def test_select_quote_with_accept_always_true_matches_the_unchecked_pick() -> None:
    text = "Alpha retrieval beats beta. Gamma retrieval also helps. Delta is unrelated."
    assert select_quote(text, "retrieval", accept=lambda q: True) in text


def test_build_pack_passes_arxiv_id_and_page_to_the_page_check() -> None:
    chunk = _chunk()
    kept = [RetrievedItem(arxiv_id="2005.11401", page=3, chunk_id=chunk.chunk_id)]
    seen: list[tuple[str, int]] = []

    def quote_ok(arxiv_id: str, page: int, quote: str) -> bool:
        seen.append((arxiv_id, page))
        return True

    build_evidence_pack(
        "r", "retrieval?", kept, {chunk.chunk_id: chunk}, _manifest(), quote_ok=quote_ok
    )
    assert seen
    assert set(seen) == {("2005.11401", 3)}
