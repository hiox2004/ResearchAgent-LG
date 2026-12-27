"""Tests for research_agent.research.usage: output-size measurement and the per-finding summary.

What this checks: `estimate_out_chars` measures the JSON text a tool would send, keeps non-ASCII
characters as they are, and does not crash on non-JSON values; `summarize_usage` converts
characters to approximate tokens, divides by verified findings, returns None when there are no
verified findings, and always carries the honesty note.
Why it matters: the harness claims to save tokens. These numbers are how that claim is shown or
disproved, so the arithmetic must be right and the "None" case must not look like "free".
How: pure functions, plain dicts, no database and no network, so the suite runs offline.
"""

import json

from research_agent.research.usage import USAGE_NOTE, estimate_out_chars, summarize_usage


def test_estimate_out_chars_matches_json_text_length() -> None:
    payload = {"a": 1, "b": ["x", "y"]}
    assert estimate_out_chars(payload) == len(json.dumps(payload, ensure_ascii=False))


def test_estimate_out_chars_keeps_non_ascii_as_characters() -> None:
    # "é" is one character in the text; json.dumps with ensure_ascii would make it six.
    assert estimate_out_chars("é") == len(json.dumps("é", ensure_ascii=False)) == 3


def test_estimate_out_chars_handles_non_json_values() -> None:
    # default=str turns the object into its repr-like string instead of raising.
    assert estimate_out_chars({"when": object()}) > 0


def test_summarize_usage_totals_and_tokens_rounded_up() -> None:
    stats = {
        "calls": 3,
        "out_chars": 401,
        "by_tool": {
            "search_papers": {"calls": 2, "out_chars": 300},
            "get_findings": {"calls": 1, "out_chars": 101},
        },
    }
    summary = summarize_usage(stats, verified_findings=4)
    assert summary["calls"] == 3
    assert summary["approx_out_tokens"] == 101  # 401 / 4 rounded up
    assert summary["tokens_per_verified_finding"] == 25.2  # 101 / 4 rounded to one decimal
    assert summary["by_tool"] == {
        "search_papers": {"calls": 2, "approx_out_tokens": 75},
        "get_findings": {"calls": 1, "approx_out_tokens": 26},
    }


def test_tokens_per_finding_is_none_when_nothing_verified() -> None:
    # Concept: zero verified findings makes the ratio undefined. None means "no data yet";
    # reporting 0 would wrongly read as "free", so this test pins the None case.
    stats = {"calls": 2, "out_chars": 800, "by_tool": {}}
    summary = summarize_usage(stats, verified_findings=0)
    assert summary["tokens_per_verified_finding"] is None
    assert summary["approx_out_tokens"] == 200


def test_empty_stats_give_zeroes_and_none() -> None:
    summary = summarize_usage({}, verified_findings=0)
    assert summary == {
        "calls": 0,
        "approx_out_tokens": 0,
        "tokens_per_verified_finding": None,
        "by_tool": {},
        "note": USAGE_NOTE,
    }


def test_note_says_output_only() -> None:
    summary = summarize_usage({"calls": 1, "out_chars": 4, "by_tool": {}}, verified_findings=1)
    assert summary["note"] == "approximate: output size only, excludes model reasoning"
    assert summary["tokens_per_verified_finding"] == 1.0
