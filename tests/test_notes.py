"""Tests for research_agent.memory.notes.

What this checks: saving, searching, listing and deleting the user's personal notes,
on both the FTS5 path and the LIKE fallback. Why it matters: the notes are the user's
own text, so they must round-trip exactly, respect the size limits, and never be
mixed up with anything else. Everything runs offline in a temporary folder.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from research_agent.memory.notes import MAX_TEXT_CHARS, NotesStore


@pytest.fixture
def store(tmp_path: Path) -> NotesStore:
    return NotesStore(tmp_path / "notes.sqlite3")


def test_save_returns_note_with_id_tags_and_utc_timestamp(store: NotesStore):
    note = store.save_note("  Retrieval needs good chunks.  ", tags=["RAG", " rag ", "chunks"])

    assert note.id >= 1
    assert note.text == "Retrieval needs good chunks."  # stripped
    assert note.tags == ["rag", "chunks"]  # lowercased and de-duplicated
    parsed = datetime.fromisoformat(note.created_at)
    assert parsed.utcoffset() is not None and parsed.utcoffset().total_seconds() == 0


def test_saved_note_survives_reopening_the_file(tmp_path: Path):
    path = tmp_path / "notes.sqlite3"
    saved = NotesStore(path).save_note("persists across processes", tags=["keep"])

    reopened = NotesStore(path).list_notes()

    assert [n.id for n in reopened] == [saved.id]
    assert reopened[0].text == "persists across processes"
    assert reopened[0].tags == ["keep"]


def test_list_notes_is_newest_first(store: NotesStore):
    first = store.save_note("first")
    second = store.save_note("second")

    assert [n.id for n in store.list_notes()] == [second.id, first.id]


def test_recall_ranks_the_note_with_more_matching_words_first(store: NotesStore):
    store.save_note("reranker sharpens the top results")
    best = store.save_note("reranker reranker: cross-encoder reranking of retrieved chunks")
    store.save_note("unrelated note about coffee")

    hits = store.recall_notes("reranker chunks", limit=5)

    assert hits[0].id == best.id
    assert all("coffee" not in n.text for n in hits)


def test_recall_matches_tags_too(store: NotesStore):
    tagged = store.save_note("look into this later", tags=["embeddings"])

    assert [n.id for n in store.recall_notes("embeddings")] == [tagged.id]


def test_recall_respects_limit_and_rejects_bad_limits(store: NotesStore):
    for i in range(4):
        store.save_note(f"graph note {i}")

    assert len(store.recall_notes("graph", limit=2)) == 2
    with pytest.raises(ValueError):
        store.recall_notes("graph", limit=0)
    with pytest.raises(ValueError):
        store.recall_notes("graph", limit=51)


def test_recall_with_only_punctuation_returns_nothing(store: NotesStore):
    store.save_note("anything at all")

    assert store.recall_notes('"" * (AND) OR') == []


def test_query_syntax_characters_do_not_break_search(store: NotesStore):
    note = store.save_note("the NOT operator is literal text here")

    # Quotes, stars and FTS keywords in user input must be treated as plain words.
    assert [n.id for n in store.recall_notes('"operator" NOT*')] == [note.id]


def test_delete_removes_note_from_list_and_search(store: NotesStore):
    keep = store.save_note("keep this one about evaluation")
    drop = store.save_note("drop this one about evaluation")

    assert store.delete_note(drop.id) is True
    assert [n.id for n in store.list_notes()] == [keep.id]
    assert [n.id for n in store.recall_notes("evaluation")] == [keep.id]


def test_delete_unknown_id_returns_false(store: NotesStore):
    assert store.delete_note(9999) is False


def test_text_limits_are_enforced(store: NotesStore):
    with pytest.raises(ValueError, match="empty"):
        store.save_note("   ")
    with pytest.raises(ValueError, match="limit"):
        store.save_note("x" * (MAX_TEXT_CHARS + 1))

    # Exactly at the limit is allowed.
    assert len(store.save_note("x" * MAX_TEXT_CHARS).text) == MAX_TEXT_CHARS


def test_tag_limits_are_enforced(store: NotesStore):
    with pytest.raises(ValueError, match="tags"):
        store.save_note("too many tags", tags=[f"t{i}" for i in range(21)])
    with pytest.raises(ValueError, match="longer"):
        store.save_note("tag too long", tags=["x" * 51])


def test_fallback_without_fts_gives_the_same_ranking(tmp_path: Path):
    with_fts = NotesStore(tmp_path / "a.sqlite3")
    without_fts = NotesStore(tmp_path / "b.sqlite3", use_fts=False)
    assert without_fts.use_fts is False
    texts = [
        "reranker sharpens the top results",
        "reranker reranker: cross-encoder reranking of retrieved chunks",
        "unrelated note about coffee",
    ]
    for text in texts:
        with_fts.save_note(text)
        without_fts.save_note(text)

    fts_top = with_fts.recall_notes("reranker chunks")[0].text
    like_top = without_fts.recall_notes("reranker chunks")[0].text

    assert fts_top == like_top == texts[1]


def test_fallback_treats_like_wildcards_literally(tmp_path: Path):
    store = NotesStore(tmp_path / "notes.sqlite3", use_fts=False)
    store.save_note("100% sure about this")
    store.save_note("unrelated text")

    # "%" in the query must not act as a wildcard that matches everything.
    assert [n.text for n in store.recall_notes("%")] == []
    assert [n.text for n in store.recall_notes("100")] == ["100% sure about this"]


def test_forcing_fts_when_unavailable_is_an_error(tmp_path: Path, monkeypatch):
    import research_agent.memory.notes as notes_module

    monkeypatch.setattr(notes_module, "_fts5_available", lambda conn: False)
    with pytest.raises(RuntimeError, match="FTS5"):
        NotesStore(tmp_path / "notes.sqlite3", use_fts=True)
