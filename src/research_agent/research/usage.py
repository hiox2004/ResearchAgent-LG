"""Output-size accounting for a research session: how much the tools returned, per verified finding.

What: `estimate_out_chars` measures one tool response; `summarize_usage` turns the ledger's
running totals into call counts, approximate output tokens, and tokens per verified finding.
Why: the harness exists to save tokens, so it has to report whether it does. A number we can
show the user (tokens of tool output per verified claim) lets a session be compared with and
without the harness. It is an honest proxy, not a bill.
How it fits: each MCP tool in tools.py measures its own response with `estimate_out_chars` and
the ledger stores it as a UsageRow; `summarize_usage` reads the totals back out for a report.
Pure functions: no database, no clock, no network.

Concept: the number is OUTPUT size only. It leaves out the model's reasoning and the input it
reads, so it understates the real cost. The `note` field says so in every summary, so nobody
can quote it as a billing figure. See Doc/decisions/007-research-harness.md.
"""

from __future__ import annotations

import json
from typing import Any

from research_agent.research.models import CHARS_PER_TOKEN

USAGE_NOTE = "approximate: output size only, excludes model reasoning"


def estimate_out_chars(payload: Any) -> int:
    """Length in characters of a tool response as it is sent: its JSON text.

    Concept: `ensure_ascii=False` keeps non-English text as itself, so the count matches the
    characters the model actually reads. `default=str` lets a stray datetime or path be measured
    instead of crashing the accounting.
    """
    return len(json.dumps(payload, default=str, ensure_ascii=False))


def _chars_to_tokens(chars: int) -> int:
    """Characters to approximate tokens, rounding up, using the same rule as estimate_tokens."""
    return -(-chars // CHARS_PER_TOKEN)


def summarize_usage(stats: dict[str, Any], verified_findings: int) -> dict[str, Any]:
    """Summarize a session's output usage from the ledger's running totals.

    `stats` is the ledger's running total: "calls", "out_chars", and "by_tool" mapping each tool
    name to its own "calls" and "out_chars".
    `tokens_per_verified_finding` is None when there are no verified findings, because dividing
    by zero would hide the fact that nothing was verified yet.
    """
    calls = int(stats.get("calls", 0))
    approx_out_tokens = _chars_to_tokens(int(stats.get("out_chars", 0)))

    # Concept: a ratio with a zero denominator has no honest value, so it is reported as None
    # rather than 0 (which would look like "free") or infinity (which is not JSON-friendly).
    if verified_findings <= 0:
        per_finding: float | None = None
    else:
        per_finding = round(approx_out_tokens / verified_findings, 1)

    by_tool: dict[str, dict[str, int]] = {}
    for tool, entry in stats.get("by_tool", {}).items():
        by_tool[tool] = {
            "calls": int(entry.get("calls", 0)),
            "approx_out_tokens": _chars_to_tokens(int(entry.get("out_chars", 0))),
        }

    return {
        "calls": calls,
        "approx_out_tokens": approx_out_tokens,
        "tokens_per_verified_finding": per_finding,
        "by_tool": by_tool,
        "note": USAGE_NOTE,
    }
