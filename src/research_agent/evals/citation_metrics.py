"""Score citation checks: how many cited quotes passed verification, and why the others failed.

What: `citation_validity` takes a list of check results and returns the counts and the rate
of valid ones, plus a tally of failure codes. Why: an answer that cites sources is only
defensible if its citations hold up when re-checked. One number (validity rate) says how
often they hold; the failure counts say which kind of error dominates, so the next fix is
aimed at the right place. How it fits: the citation verifier produces one check per cited
quote; this function turns a batch of them into the numbers written to the results ledger.

Concept: `typing.Protocol` describes the shape a check must have without importing the
class that makes it. This module only needs `.valid` and `.failures`, so it does not depend
on the verifier. Any object with those two attributes counts, which keeps the metric code
testable with tiny hand-built objects.
"""

from collections import Counter
from typing import Any, Protocol


class CheckLike(Protocol):
    """The minimum a citation check must expose to be scored."""

    valid: bool  # True when the quote was found verbatim in the cited chunk and PDF
    failures: list[str]  # short failure codes, e.g. "quote_not_in_chunk"; empty when valid


def citation_validity(checks: list[Any]) -> dict[str, Any]:
    """Summarise a batch of checks: counts, validity rate, and failure-code counts.

    `validity_rate` is n_valid / n, and 0.0 for an empty batch. The rate is deliberately
    not rounded here; the report decides how to display it. Failure counts tally every code
    in every check, so one check with two failures adds one to each code it carries.
    """
    # Concept: annotated as list[Any] so callers can pass any sequence of check objects.
    # Each element is still typed by CheckLike when we read .valid and .failures below.
    typed: list[CheckLike] = list(checks)
    n = len(typed)
    n_valid = sum(1 for c in typed if c.valid)
    failure_counts: Counter[str] = Counter()
    for c in typed:
        failure_counts.update(c.failures)
    return {
        "n": n,
        "n_valid": n_valid,
        "validity_rate": (n_valid / n) if n else 0.0,
        "failure_counts": dict(failure_counts),
    }
