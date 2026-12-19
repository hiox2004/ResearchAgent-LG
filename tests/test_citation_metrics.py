"""Tests for citation_validity().

What: checks the counts, the validity rate (including the empty-batch case), and the tally of
failure codes. Why: these numbers go into the results ledger as defensible claims, so the
arithmetic must be exact. How it fits: the checks here are tiny hand-built objects with the
two attributes the metric reads (`valid`, `failures`). No verifier is imported, so the tests
pass without network and without the citation verifier module.
"""

from dataclasses import dataclass, field

from research_agent.evals.citation_metrics import citation_validity


@dataclass
class FakeCheck:
    """Stands in for a verifier result: only .valid and .failures are read."""

    valid: bool
    failures: list[str] = field(default_factory=list)


def test_empty_batch_has_zero_rate_not_division_error() -> None:
    result = citation_validity([])
    assert result == {"n": 0, "n_valid": 0, "validity_rate": 0.0, "failure_counts": {}}


def test_counts_and_rate_for_mixed_checks() -> None:
    checks = [
        FakeCheck(valid=True),
        FakeCheck(valid=True),
        FakeCheck(valid=False, failures=["quote_not_in_chunk"]),
        FakeCheck(valid=False, failures=["hash_mismatch", "quote_not_in_chunk"]),
    ]
    result = citation_validity(checks)
    assert result["n"] == 4
    assert result["n_valid"] == 2
    assert result["validity_rate"] == 0.5
    # One check may carry several codes; each code is counted once per check that has it.
    assert result["failure_counts"] == {"quote_not_in_chunk": 2, "hash_mismatch": 1}


def test_all_valid_gives_rate_one_and_no_failures() -> None:
    result = citation_validity([FakeCheck(valid=True), FakeCheck(valid=True)])
    assert result["validity_rate"] == 1.0
    assert result["failure_counts"] == {}


def test_all_invalid_gives_rate_zero() -> None:
    result = citation_validity([FakeCheck(valid=False, failures=["unknown_chunk"])])
    assert result["n"] == 1
    assert result["n_valid"] == 0
    assert result["validity_rate"] == 0.0
    assert result["failure_counts"] == {"unknown_chunk": 1}


def test_any_object_with_the_two_attributes_is_accepted() -> None:
    # Concept: typing.Protocol is structural. A SimpleNamespace with the same attributes is
    # enough; no inheritance from a shared base class is needed.
    from types import SimpleNamespace

    checks = [SimpleNamespace(valid=True, failures=[])]
    assert citation_validity(checks)["n_valid"] == 1
