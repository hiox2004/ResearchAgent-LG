"""Tests for the chunker: the rules that decide what each retrieval chunk contains.

Each test builds small Block lists directly, so the rule under test is the only thing
that varies. The blocks never touch a PDF, which keeps the tests fast and deterministic.
"""

import hashlib

from research_agent.ingestion.chunking import CHUNKER_VERSION, chunk_blocks
from research_agent.schemas import Block


def _body(text: str, page: int = 1) -> Block:
    """A normal body paragraph on the given page."""
    return Block(page=page, text=text, font_size=10.0, is_heading=False)


def _heading(text: str, page: int = 1) -> Block:
    """A section heading on the given page."""
    return Block(page=page, text=text, font_size=14.0, is_heading=True)


def _chunk(blocks: list[Block], **overrides: object):  # type: ignore[no-untyped-def]
    """Run chunk_blocks with fixed document metadata; keyword overrides change one setting."""
    settings: dict[str, object] = {
        "arxiv_id": "2005.11401",
        "arxiv_version": 4,
        "pdf_sha256": "abc123",
    }
    settings.update(overrides)
    return chunk_blocks(blocks, **settings)  # type: ignore[arg-type]


def test_short_section_gives_one_chunk_with_section_and_page() -> None:
    blocks = [
        _heading("Introduction", page=2),
        _body("Retrieval grounds a language model in documents it can cite.", page=2),
    ]

    chunks = _chunk(blocks)

    assert len(chunks) == 1
    assert chunks[0].section == "Introduction"
    assert chunks[0].page == 2
    assert chunks[0].text == "Retrieval grounds a language model in documents it can cite."
    assert chunks[0].doc_id == "2005.11401v4"
    assert chunks[0].chunker_version == CHUNKER_VERSION


def test_text_before_any_heading_is_front_matter() -> None:
    chunks = _chunk([_body("A preamble paragraph that comes before any section heading.")])

    assert len(chunks) == 1
    assert chunks[0].section == "Front matter"


def test_heading_text_is_not_included_in_chunk_text() -> None:
    blocks = [
        _heading("Methodology Overview"),
        _body("We index the corpus with dense vectors and rerank the top results."),
    ]

    chunks = _chunk(blocks)

    assert len(chunks) == 1
    assert "Methodology Overview" not in chunks[0].text
    assert chunks[0].section == "Methodology Overview"


def test_chunks_never_cross_a_page_boundary() -> None:
    # Same section on both pages: without the page rule these would merge into one chunk.
    blocks = [
        _heading("Results", page=1),
        _body("The first page reports accuracy on the held-out split of the benchmark.", page=1),
        _body("The second page reports latency measured on a single consumer GPU.", page=2),
    ]

    chunks = _chunk(blocks)

    assert [c.page for c in chunks] == [1, 2]
    assert [c.section for c in chunks] == ["Results", "Results"]
    assert "accuracy" in chunks[0].text and "latency" not in chunks[0].text


def test_long_block_is_split_and_every_chunk_is_bounded() -> None:
    long_text = " ".join(f"word{i:04d}" for i in range(1000))  # about 9000 characters

    chunks = _chunk([_body(long_text)], max_chars=1500, overlap_chars=200)

    assert len(chunks) > 1
    for chunk in chunks:
        # max_chars of new text, plus the overlap tail, plus the one joining space.
        assert len(chunk.text) <= 1500 + 200 + 1


def test_consecutive_split_chunks_share_overlap_text() -> None:
    long_text = " ".join(f"word{i:04d}" for i in range(1000))

    chunks = _chunk([_body(long_text)], max_chars=1500, overlap_chars=200)

    # Concept under test: overlap. The start of each chunk repeats the end of the one before.
    # The overlap is at most 200 characters, so its first word must be inside the last
    # 200 characters of the previous chunk, and it must be a whole word.
    assert len(chunks) > 1
    for before, after in zip(chunks, chunks[1:], strict=False):
        first_word_of_after = after.text.split(" ")[0]
        assert first_word_of_after.startswith("word")
        assert first_word_of_after in before.text[-201:]


def test_split_respects_sentence_boundaries() -> None:
    sentences = [
        f"Sentence number {i} explains one small step of the method in plain words."
        for i in range(60)
    ]
    long_text = " ".join(sentences)

    chunks = _chunk([_body(long_text)], max_chars=600, overlap_chars=80)

    assert len(chunks) > 1
    # Every sentence must appear whole in at least one chunk: no sentence was cut in the middle.
    for sentence in sentences:
        assert any(sentence in chunk.text for chunk in chunks)
    # The first chunk ends at a sentence end, because the cut was made between sentences.
    assert chunks[0].text.endswith(".")


def test_very_long_word_run_is_hard_cut_at_max_chars() -> None:
    no_spaces = "x" * 4000  # no space, so no word boundary exists at all

    chunks = _chunk([_body(no_spaces)], max_chars=1500, overlap_chars=200)

    assert [len(c.text) for c in chunks] == [1500, 1500, 1000]
    assert "".join(c.text for c in chunks) == no_spaces


def test_hard_cut_on_spaces_never_splits_a_word() -> None:
    long_text = " ".join(f"token{i:04d}" for i in range(800))

    chunks = _chunk([_body(long_text)], max_chars=500, overlap_chars=60)

    assert len(chunks) > 1
    for chunk in chunks:
        for word in chunk.text.split():
            assert len(word) == len("token0000")


def test_references_are_dropped_and_appendix_is_kept() -> None:
    blocks = [
        _heading("Introduction"),
        _body("The introduction describes the problem this paper tries to solve."),
        _heading("6 References"),
        _body("[1] Smith, J. A reference entry that should never appear in any chunk."),
        _heading("Appendix A"),
        _body("The appendix holds extra proofs that readers may want to check."),
    ]

    chunks = _chunk(blocks)

    texts = " ".join(c.text for c in chunks)
    assert "reference entry" not in texts
    assert "introduction describes" in texts
    assert "appendix holds extra proofs" in texts
    assert [c.section for c in chunks] == ["Introduction", "Appendix A"]


def test_bibliography_heading_is_also_dropped() -> None:
    blocks = [
        _heading("Conclusion"),
        _body("We conclude that retrieval improves grounded answers on this benchmark."),
        _heading("Bibliography:"),
        _body("Doe, A. (2020). A bibliography line that must not reach the index."),
    ]

    chunks = _chunk(blocks)

    assert len(chunks) == 1
    assert "bibliography line" not in chunks[0].text


def test_tiny_chunks_are_dropped() -> None:
    blocks = [
        _body("42"),  # a stray page number: far below min_chars
        _heading("Results"),
        _body("This paragraph is long enough to survive the minimum length filter."),
    ]

    chunks = _chunk(blocks, min_chars=40)

    assert len(chunks) == 1
    assert chunks[0].text.startswith("This paragraph")


def test_chunking_is_deterministic() -> None:
    blocks = [
        _heading("Method"),
        _body(" ".join(f"word{i:04d}" for i in range(500))),
        _body("A second paragraph that is short but still well above the minimum size."),
    ]

    first = _chunk(blocks)
    second = _chunk(blocks)

    assert first == second


def test_chunk_ids_are_unique_and_sequential() -> None:
    blocks = [
        _heading("Results", page=1),
        _body(" ".join(f"word{i:04d}" for i in range(600)), page=1),
        _body("A paragraph on page two that carries its own complete sentence.", page=2),
        _heading("Discussion", page=2),
        _body("The discussion paragraph is also long enough to be kept as a chunk.", page=2),
    ]

    chunks = _chunk(blocks)

    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert [c.chunk_id for c in chunks] == [f"2005.11401v4:{i}" for i in range(len(chunks))]
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_content_hash_is_sha256_of_text() -> None:
    chunks = _chunk([_body("Hashing the text lets us detect duplicates and changes.")])

    assert len(chunks) == 1
    expected = hashlib.sha256(chunks[0].text.encode("utf-8")).hexdigest()
    assert chunks[0].content_hash == expected
