"""Tests for research_agent.research.ledger.

What this checks: the research ledger's rules. Findings dedupe on (session, source, normalized
quote), results stay inside their own session, stance and verified filters work, claim search
works on both the FTS5 path and the LIKE fallback, source adds are idempotent, unknown ids
raise, usage totals add up, and data survives reopening the file. Why it matters: the ledger is
the memory that stops Claude re-reading and re-spending tokens, so a silent duplicate, a leak
between sessions, or a lost finding would undo the point of it. Everything runs offline in a
temporary folder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from research_agent.research import ledger as ledger_module
from research_agent.research.ledger import LedgerError, ResearchLedger
from research_agent.research.models import Finding, OpenQuestion, Source

SOURCE_ID = "paper:2005.11401"
QUOTE = "Retrieval-augmented generation combines a parametric memory with a retriever."


@pytest.fixture
def ledger(tmp_path: Path) -> ResearchLedger:
    return ResearchLedger(tmp_path / "research.db")


def _id(row: Finding | OpenQuestion) -> int:
    assert row.id is not None
    return row.id


def _source(source_id: str = SOURCE_ID, title: str = "RAG paper") -> Source:
    return Source(
        id=source_id,
        kind="paper",
        title=title,
        arxiv_id="2005.11401",
        fetched_at="2026-01-01T00:00:00+00:00",
    )


def _finding(session_id: str, claim: str, quote: str = QUOTE, **overrides: Any) -> Finding:
    values: dict[str, Any] = {
        "session_id": session_id,
        "source_id": SOURCE_ID,
        "claim": claim,
        "quote": quote,
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    values.update(overrides)
    return Finding(**values)


def test_open_session_returns_id_goal_and_utc_time(ledger: ResearchLedger):
    session = ledger.open_session("  How does RAG work?  ")

    assert len(session.id) == 12
    assert session.goal == "How does RAG work?"
    assert session.closed_at is None
    assert ledger.get_session(session.id) == session


def test_empty_goal_is_rejected(ledger: ResearchLedger):
    with pytest.raises(LedgerError):
        ledger.open_session("   ")


def test_close_session_sets_closed_at_once(ledger: ResearchLedger):
    session = ledger.open_session("goal")

    closed = ledger.close_session(session.id)
    again = ledger.close_session(session.id)

    assert closed.closed_at is not None
    assert again.closed_at == closed.closed_at


def test_unknown_session_ids_raise(ledger: ResearchLedger):
    with pytest.raises(LedgerError):
        ledger.close_session("nope")
    with pytest.raises(LedgerError):
        ledger.add_finding(_finding("nope", "a claim"))
    with pytest.raises(LedgerError):
        ledger.add_question("nope", "a question")
    with pytest.raises(LedgerError):
        ledger.record_usage("nope", "search_papers", 10)
    assert ledger.get_session("nope") is None


def test_add_source_is_idempotent_and_returns_stored_row(ledger: ResearchLedger):
    first = ledger.add_source(_source(title="first title"))
    second = ledger.add_source(_source(title="changed title"))

    assert second == first
    assert second.title == "first title"
    assert ledger.get_source(SOURCE_ID) == first


def test_unknown_source_is_none(ledger: ResearchLedger):
    assert ledger.get_source("web:000000000000") is None


def test_add_finding_stores_and_returns_id(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    finding = _finding(session.id, "RAG pairs memory with retrieval", verified=True)

    stored, created = ledger.add_finding(finding)

    assert created is True
    assert stored.id is not None
    assert stored.verified is True
    assert stored.failures == []
    assert ledger.findings(session.id) == [stored]


def test_failures_and_page_round_trip(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    finding = _finding(
        session.id,
        "a claim",
        page=3,
        verified=False,
        failures=["quote_not_found", "page_out_of_range"],
    )

    stored, _ = ledger.add_finding(finding)
    loaded = ledger.findings(session.id)[0]

    assert loaded.failures == ["quote_not_found", "page_out_of_range"]
    assert loaded.page == 3
    assert loaded.verified is False
    assert loaded == stored


def test_duplicate_quote_returns_existing_and_does_not_change_it(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    original, created_first = ledger.add_finding(_finding(session.id, "original claim"))
    # Same quote, different spacing and case: normalizes to the same text.
    spelled_differently = (
        "retrieval-augmented generation COMBINES a parametric memory  with a retriever."
    )

    duplicate, created_second = ledger.add_finding(
        _finding(session.id, "a rewritten claim", quote=spelled_differently, verified=True)
    )

    assert created_first is True
    assert created_second is False
    assert duplicate == original
    assert ledger.count_findings(session.id) == 1


def test_same_quote_from_another_source_is_not_a_duplicate(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    ledger.add_finding(_finding(session.id, "claim one"))

    _, created = ledger.add_finding(_finding(session.id, "claim two", source_id="paper:other"))

    assert created is True
    assert ledger.count_findings(session.id) == 2


def test_findings_are_scoped_to_their_session(ledger: ResearchLedger):
    first = ledger.open_session("first goal")
    second = ledger.open_session("second goal")
    ledger.add_finding(_finding(first.id, "only in first"))
    ledger.add_finding(_finding(second.id, "only in second"))

    assert [f.claim for f in ledger.findings(first.id)] == ["only in first"]
    assert [f.claim for f in ledger.findings(second.id)] == ["only in second"]
    # The quote stored in both sessions is not a duplicate across them: each session keeps one.
    assert ledger.count_findings(first.id) == 1
    assert ledger.count_findings(second.id) == 1
    third = ledger.open_session("third goal")
    _, created = ledger.add_finding(_finding(third.id, "same quote, new session"))
    assert created is True


def test_stance_and_verified_filters(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    supported, _ = ledger.add_finding(_finding(session.id, "supports", verified=True))
    contested, _ = ledger.add_finding(
        _finding(session.id, "contests", quote="A different quote that is long enough to count.")
    )
    ledger.set_stance(_id(contested), "contested")

    assert [f.id for f in ledger.findings(session.id, stance="contested")] == [contested.id]
    assert ledger.count_findings(session.id, stance="supported") == 1
    assert [f.id for f in ledger.findings(session.id, verified=True)] == [supported.id]
    assert ledger.count_findings(session.id, verified=False) == 1


def test_findings_are_ordered_by_id_with_limit_and_offset(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    ids = []
    for index in range(4):
        stored, _ = ledger.add_finding(
            _finding(session.id, f"claim {index}", quote=f"quote number {index} is long enough")
        )
        ids.append(stored.id)

    page = ledger.findings(session.id, limit=2, offset=1)

    assert [f.id for f in page] == ids[1:3]
    assert len(ledger.findings(session.id, offset=2)) == 2


def test_set_stance_updates_and_unknown_id_raises(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    stored, _ = ledger.add_finding(_finding(session.id, "a claim"))

    updated = ledger.set_stance(_id(stored), "ruled_out")

    assert updated.stance == "ruled_out"
    assert ledger.findings(session.id)[0].stance == "ruled_out"
    with pytest.raises(LedgerError):
        ledger.set_stance(999_999, "supported")


def test_search_claims_finds_words_within_one_session(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    other = ledger.open_session("other goal")
    best, _ = ledger.add_finding(
        _finding(session.id, "reranker improves retrieval quality", quote="quote about rerankers")
    )
    ledger.add_finding(
        _finding(session.id, "coffee is unrelated", quote="quote about coffee beans here")
    )
    ledger.add_finding(
        _finding(other.id, "reranker in another session", quote="other session quote text")
    )

    hits = ledger.search_claims(session.id, "reranker retrieval", limit=5)

    assert hits[0].id == best.id
    assert all(f.session_id == session.id for f in hits)
    assert all("coffee" not in f.claim for f in hits)


def test_search_claims_verified_only(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    ledger.add_finding(_finding(session.id, "vector index claim", verified=False))
    verified, _ = ledger.add_finding(
        _finding(
            session.id, "vector index verified", quote="a verified vector quote here", verified=True
        )
    )

    hits = ledger.search_claims(session.id, "vector", verified_only=True)

    assert [f.id for f in hits] == [verified.id]


def test_search_with_no_words_returns_empty(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    ledger.add_finding(_finding(session.id, "some claim"))

    assert ledger.search_claims(session.id, "!!! ... ") == []


def test_search_limit_out_of_range_raises(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    with pytest.raises(LedgerError):
        ledger.search_claims(session.id, "claim", limit=0)


def test_search_like_fallback_matches_and_ranks(tmp_path: Path, monkeypatch):
    # Concept: the probe decides whether FTS5 is used. Making it report "no FTS5" forces the
    # LIKE path, which must still scope to the session and rank by matching words.
    monkeypatch.setattr(ledger_module, "_fts5_available", lambda conn: False)
    ledger = ResearchLedger(tmp_path / "fallback.db")
    assert ledger.fts_available is False
    session = ledger.open_session("goal")
    other = ledger.open_session("other")
    best, _ = ledger.add_finding(
        _finding(session.id, "dense retrieval beats sparse retrieval", quote="quote one long")
    )
    ledger.add_finding(_finding(session.id, "dense models are costly", quote="quote two long"))
    ledger.add_finding(_finding(session.id, "unrelated coffee note", quote="quote three long"))
    ledger.add_finding(_finding(other.id, "dense retrieval elsewhere", quote="quote four long"))

    hits = ledger.search_claims(session.id, "dense retrieval")

    assert hits[0].id == best.id
    assert all(f.session_id == session.id for f in hits)
    assert all("coffee" not in f.claim for f in hits)


def test_question_is_deduplicated_while_unresolved(ledger: ResearchLedger):
    session = ledger.open_session("goal")

    first = ledger.add_question(session.id, "Does reranking help on long documents?")
    second = ledger.add_question(session.id, "  does RERANKING help on long documents? ")

    assert second == first
    assert len(ledger.questions(session.id)) == 1


def test_resolved_question_allows_a_new_one_with_same_text(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    first = ledger.add_question(session.id, "Is the index rebuilt nightly?")
    resolved = ledger.resolve_question(_id(first), "Yes, by the cron job.")

    fresh = ledger.add_question(session.id, "Is the index rebuilt nightly?")

    assert resolved.resolved is True
    assert resolved.resolution == "Yes, by the cron job."
    assert fresh.id != first.id
    assert [q.id for q in ledger.questions(session.id, resolved=False)] == [fresh.id]
    assert [q.id for q in ledger.questions(session.id, resolved=True)] == [first.id]


def test_resolving_twice_or_unknown_question_raises(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    question = ledger.add_question(session.id, "A question to close")
    ledger.resolve_question(_id(question), "answered")

    with pytest.raises(LedgerError):
        ledger.resolve_question(_id(question), "answered again")
    with pytest.raises(LedgerError):
        ledger.resolve_question(999_999, "no such question")


def test_empty_question_is_rejected(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    with pytest.raises(LedgerError):
        ledger.add_question(session.id, "  ")


def test_usage_totals_overall_and_per_tool(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    other = ledger.open_session("other")
    ledger.record_usage(session.id, "search_papers", 1200)
    ledger.record_usage(session.id, "search_papers", 300)
    ledger.record_usage(session.id, "session_brief", 800)
    ledger.record_usage(other.id, "search_papers", 9999)

    stats = ledger.usage_stats(session.id)

    assert stats == {
        "calls": 3,
        "out_chars": 2300,
        "by_tool": {
            "search_papers": {"calls": 2, "out_chars": 1500},
            "session_brief": {"calls": 1, "out_chars": 800},
        },
    }


def test_usage_for_empty_session_is_zero(ledger: ResearchLedger):
    session = ledger.open_session("goal")

    assert ledger.usage_stats(session.id) == {"calls": 0, "out_chars": 0, "by_tool": {}}


def test_negative_usage_is_rejected(ledger: ResearchLedger):
    session = ledger.open_session("goal")
    with pytest.raises(LedgerError):
        ledger.record_usage(session.id, "search_papers", -1)


def test_data_persists_across_ledger_instances(tmp_path: Path):
    path = tmp_path / "persist.db"
    first = ResearchLedger(path)
    session = first.open_session("durable goal")
    first.add_source(_source())
    stored, _ = first.add_finding(_finding(session.id, "persisted claim", verified=True))
    question = first.add_question(session.id, "still open?")
    first.record_usage(session.id, "search_papers", 42)

    second = ResearchLedger(path)

    assert second.get_session(session.id) is not None
    assert second.get_source(SOURCE_ID) is not None
    assert second.findings(session.id) == [stored]
    assert second.questions(session.id) == [question]
    assert second.usage_stats(session.id)["out_chars"] == 42
    _, created = second.add_finding(_finding(session.id, "again"))
    assert created is False
