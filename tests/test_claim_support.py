"""Tests for research_agent.research.claim_support: the offline claim-versus-quote hint.

What this checks: a claim that restates its quote gets a True hint; a claim whose number differs
from the quote's gets a False hint and names the number; an unrelated claim gets False; an empty
claim is refused with a reason; and "85.9%" and "85.9" count as the same number.
Why it matters: the hint is the only check on whether a quote backs its claim, so the cases where
it must fire (and where it must stay quiet) are pinned down here.
How: pure function calls only. No network, no ledger, no files.
"""

from research_agent.research.claim_support import MIN_OVERLAP, check_support

RAG_QUOTE = "Retrieval-augmented generation combines a retriever with a generator."


def test_claim_that_restates_its_quote_gets_a_true_hint() -> None:
    result = check_support(
        "Retrieval-augmented generation combines a retriever with a generator", RAG_QUOTE
    )
    assert result.supported_hint is True
    assert result.overlap == 1.0
    assert result.missing_numbers == []
    assert result.reasons == []


def test_changed_number_gets_a_false_hint_and_is_named() -> None:
    result = check_support(
        "Accuracy reaches 85.9% on the benchmark",
        "Accuracy reaches 81.2% on the benchmark",
    )
    assert result.supported_hint is False
    assert result.missing_numbers == ["85.9"]
    # The words still overlap well: the number alone is what makes this flagged.
    assert result.overlap >= MIN_OVERLAP
    assert any("85.9" in reason for reason in result.reasons)


def test_unrelated_claim_gets_a_false_hint() -> None:
    result = check_support(
        "Transformers were invented by a team at a research lab with 37 members.",
        RAG_QUOTE,
    )
    assert result.supported_hint is False
    assert result.overlap < MIN_OVERLAP
    assert "37" in result.missing_numbers


def test_empty_claim_is_refused_with_a_reason() -> None:
    for claim in ("", "   "):
        result = check_support(claim, RAG_QUOTE)
        assert result.supported_hint is False
        assert result.overlap == 0.0
        assert result.missing_numbers == []
        assert result.reasons == ["claim is empty"]


def test_percent_sign_does_not_change_the_number() -> None:
    # "85.9%" in the claim and "85.9" in the quote are the same number, in either direction.
    with_percent = check_support("The score is 85.9%", "The score is 85.9 points")
    assert with_percent.missing_numbers == []
    assert with_percent.supported_hint is True

    without_percent = check_support("The score is 85.9 points", "The score is 85.9%")
    assert without_percent.missing_numbers == []
    assert without_percent.supported_hint is True


def test_thousands_separator_is_ignored_and_duplicates_are_listed_once() -> None:
    result = check_support(
        "Over 1,000 documents and 1,000 queries", "1000 documents and 1000 queries"
    )
    assert result.missing_numbers == []
    missing = check_support("Ten 2-bit codes and 2-bit codes", "Ten codes")
    assert missing.missing_numbers == ["2"]


def test_stopword_only_claim_is_flagged_not_passed() -> None:
    result = check_support("The of and a", RAG_QUOTE)
    assert result.supported_hint is False
    assert result.overlap == 0.0


def test_check_is_deterministic() -> None:
    first = check_support("RAG pairs a retriever with 2 generators", RAG_QUOTE)
    second = check_support("RAG pairs a retriever with 2 generators", RAG_QUOTE)
    assert first == second
