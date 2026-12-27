"""Compact session brief and markdown report for the research harness.

What: pure functions that turn a session's ledger rows (already split into verified findings,
open questions, and so on) into two text outputs. `build_brief` makes a short plain-text summary
that fits a token budget, for Claude to read at the start of a step. `build_report` makes a
markdown report skeleton with numbered findings and a source list, for the final answer.
Why: the whole point of the harness is that Claude does not re-read raw results. The brief is
the memory it carries between steps, so it must stay small and say what it left out.
How it fits: ledger.py and tools.py fetch the rows and call these functions; nothing here
touches the database or the filesystem. The inputs are the contract types in models.py.

Concept: every string in these outputs came from the model (claims, quotes, questions). That
text is untrusted when it is echoed back, because a claim could contain "</tool_result>" or a
fake instruction. `sanitize` removes the markup characters and flattens newlines so the echoed
text cannot pretend to be structure.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

from research_agent.research.models import (
    CHARS_PER_TOKEN,
    DEFAULT_BRIEF_TOKENS,
    Finding,
    OpenQuestion,
    Session,
    Source,
    estimate_tokens,
)

# Concept: a footer line is always reserved room at the end of the brief, so a brief that omits
# items can still say so without breaking the budget. 80 characters covers the longest footer.
_FOOTER_RESERVE_CHARS = 80
_GOAL_PREFIX = "GOAL: "
_WHITESPACE = re.compile(r"\s+")


def sanitize(text: str) -> str:
    """Make model-written text safe to echo: one line, no angle brackets.

    Concept: newlines and runs of spaces collapse to one space, so a claim cannot start a fake
    section header inside the brief. Angle brackets become parentheses, so echoed text cannot
    look like a tag such as "</result>" to whatever reads the tool output.
    """
    flat = _WHITESPACE.sub(" ", text).strip()
    return flat.replace("<", "(").replace(">", ")")


def source_tag(source: Source | None, page: int | None) -> str:
    """Short human label for where a finding came from.

    Papers read "arXiv:2005.11401" with " p.N" appended when a page is known. Web pages read as
    their host name, such as "example.com". A missing source or an unusable URL reads "unknown".
    """
    if source is None:
        return "unknown"
    if source.kind == "paper":
        # Concept: a paper's stable label is its arXiv id. Without one, fall back to the title
        # rather than inventing an arXiv prefix for a paper we cannot name that way.
        base = f"arXiv:{source.arxiv_id}" if source.arxiv_id else (source.title or "unknown")
        if page is not None:
            base = f"{base} p.{page}"
        return sanitize(base)
    if source.kind == "web":
        host = None
        if source.url:
            try:
                host = urlparse(source.url).hostname
            except ValueError:
                host = None
        return sanitize(host) if host else "unknown"
    return "unknown"


def _finding_line(finding: Finding, sources: dict[str, Source]) -> str:
    """One brief line for a finding: id, claim, then the source label in parentheses."""
    tag = source_tag(sources.get(finding.source_id), finding.page)
    return f"F{finding.id} {sanitize(finding.claim)} ({tag})"


def _question_line(question: OpenQuestion) -> str:
    """One brief line for an open question: its id and its text."""
    return f"Q{question.id} {sanitize(question.text)}"


def _render(
    goal_line: str,
    sections: list[tuple[str, list[str]]],
    omitted: dict[str, int],
) -> str:
    """Assemble the brief text from already-chosen lines, plus a footer if anything was cut.

    `sections` is a fixed-order list of (heading, lines); empty sections are skipped so the
    brief never shows an empty header.
    """
    lines = [goal_line]
    for heading, body in sections:
        if body:
            lines.append(f"{heading}:")
            lines.extend(body)
    total_omitted = sum(omitted.values())
    if total_omitted:
        lines.append(
            f"[{total_omitted} item(s) omitted to fit the budget; call get_findings for the rest]"
        )
    return "\n".join(lines)


def build_brief(
    session: Session,
    supported: list[Finding],
    contested: list[Finding],
    ruled_out: list[Finding],
    open_questions: list[OpenQuestion],
    sources: dict[str, Source],
    token_budget: int = DEFAULT_BRIEF_TOKENS,
) -> dict[str, Any]:
    """Build the session brief, filling items in priority order until the budget is full.

    Priority: goal, then open questions, then supported findings (newest first), then contested,
    then ruled out. Filling stops at the first item that would push the estimate over budget, so
    the kept items are always the highest-priority prefix of each list. `finding` lists must hold
    verified findings only; the caller does that filtering.
    """
    # Concept: the goal is the one line that is never dropped. If it is too long for the budget,
    # it is cut with "..." rather than letting the whole brief overflow.
    goal_room = max(
        0, token_budget * CHARS_PER_TOKEN - len(_GOAL_PREFIX) - 1 - _FOOTER_RESERVE_CHARS
    )
    goal = sanitize(session.goal)
    if len(goal) > goal_room:
        goal = goal[: max(0, goal_room - 3)] + "..."
    goal_line = f"{_GOAL_PREFIX}{goal}"

    # Concept: newest first means a later finding that refines an earlier one is seen first.
    # Ties on the timestamp fall back to id, so the order is fully deterministic.
    def newest_first(items: list[Finding]) -> list[Finding]:
        return sorted(items, key=lambda f: (f.created_at, f.id or 0), reverse=True)

    unresolved = [q for q in open_questions if not q.resolved]
    # Each pool is (section key, heading, candidate lines in priority order).
    pools: list[tuple[str, str, list[str]]] = [
        ("open_questions", "OPEN", [_question_line(q) for q in unresolved]),
        (
            "supported",
            "SUPPORTED",
            [_finding_line(f, sources) for f in newest_first(supported)],
        ),
        (
            "contested",
            "CONTESTED",
            [_finding_line(f, sources) for f in newest_first(contested)],
        ),
        (
            "ruled_out",
            "RULED OUT",
            [_finding_line(f, sources) for f in newest_first(ruled_out)],
        ),
    ]

    kept: dict[str, int] = {key: 0 for key, _, _ in pools}
    total: dict[str, int] = {key: len(lines) for key, _, lines in pools}

    def assemble() -> str:
        sections = []
        omitted = {}
        for key, heading, lines in pools:
            sections.append((heading, lines[: kept[key]]))
            omitted[key] = total[key] - kept[key]
        return _render(goal_line, sections, omitted)

    # Concept: greedy fill with a re-check. Each addition is rendered and measured, so the
    # footer's own length and the section headers are counted exactly, not guessed.
    # Concept: strict priority. The first item that does not fit ends filling for every lower
    # priority pool too, so a cheap low-priority line never displaces a higher-priority one.
    full = False
    for key, _, _lines in pools:
        while kept[key] < total[key] and not full:
            kept[key] += 1
            if estimate_tokens(assemble()) > token_budget:
                kept[key] -= 1
                full = True
        if full:
            break

    text = assemble()
    truncated = {
        "supported": total["supported"] - kept["supported"],
        "contested": total["contested"] - kept["contested"],
        "ruled_out": total["ruled_out"] - kept["ruled_out"],
        "open_questions": total["open_questions"] - kept["open_questions"],
    }
    return {
        "session_id": session.id,
        "goal": session.goal,
        "text": text,
        "approx_tokens": estimate_tokens(text),
        "truncated": truncated,
    }


def build_report(
    session: Session,
    supported: list[Finding],
    sources: dict[str, Source],
    open_questions: list[OpenQuestion],
    unverified_count: int,
) -> str:
    """Markdown report skeleton: goal, numbered findings, sources, gaps, and an unverified count.

    Each distinct source gets a number the first time a finding cites it, and keeps that number.
    Only the findings passed in appear; the caller decides what is verified.
    """
    lines = [f"# {sanitize(session.goal)}", ""]

    # Concept: source numbers are assigned in first-use order, so the reader meets [1] first.
    source_numbers: dict[str, int] = {}
    finding_lines: list[str] = []
    for index, finding in enumerate(supported, start=1):
        if finding.source_id not in source_numbers:
            source_numbers[finding.source_id] = len(source_numbers) + 1
        number = source_numbers[finding.source_id]
        finding_lines.append(f"{index}. {sanitize(finding.claim)} [{number}]")

    lines.append("## Findings")
    lines.append("")
    lines.extend(finding_lines or ["_No verified findings yet._"])
    lines.append("")

    if source_numbers:
        lines.append("## Sources")
        lines.append("")
        for source_id, number in source_numbers.items():
            source = sources.get(source_id)
            parts = [source_tag(source, None)]
            if source is not None and source.title:
                parts.append(sanitize(source.title))
            if source is not None and source.url:
                parts.append(sanitize(source.url))
            lines.append(f"[{number}] " + ", ".join(parts))
        lines.append("")

    unresolved = [q for q in open_questions if not q.resolved]
    if unresolved:
        lines.append("## Gaps")
        lines.append("")
        lines.extend(f"- {sanitize(q.text)}" for q in unresolved)
        lines.append("")

    if unverified_count > 0:
        lines.append(f"{unverified_count} unverified claims were omitted.")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
