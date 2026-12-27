"""MCP tools of the research harness: session memory, a verification gate, short outputs.

What: `register_research_tools` adds eleven tools and one prompt to a FastMCP server. A session
holds a goal; sources are registered (a paper id, or a web page the SERVER fetches); findings
are claims with a quote, and the gate (`verify_finding`) decides whether the quote really is in
the source. The brief and the report show only verified findings. Why: Claude does the research
(web search, Haiku subagents); what it lacks is memory between steps, a way to know a quote is
real, and a reason to keep outputs short. How it fits: server.py calls this once; every tool
reads and writes the ResearchLedger, calls the pure functions in brief.py and usage.py, and
verify.py is the only code that can mark a finding verified.

Concept: we direct, we do not force. Nothing here makes Claude call these tools. The hard
guarantee is narrow and real: an unverified claim is stored for audit but never appears in a
brief or a report. Every reply is small on purpose, and its size is recorded per session so the
token cost of a research run can be measured.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from mcp.server.fastmcp import FastMCP

from research_agent.research.brief import build_brief, build_report, sanitize, source_tag
from research_agent.research.claim_support import check_support
from research_agent.research.ledger import LedgerError, ResearchLedger
from research_agent.research.models import (
    DEFAULT_BRIEF_TOKENS,
    Finding,
    Source,
    Stance,
)
from research_agent.research.sources import SourceError, register_paper, register_web
from research_agent.research.usage import estimate_out_chars, summarize_usage
from research_agent.research.verify import verify_finding

_ARXIV_ID = re.compile(r"^(?:paper:)?(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$")
_STANCES = ("supported", "contested", "ruled_out")

# Concept: bounds on what a caller may ask for. A brief budget of a few thousand tokens is
# already larger than the whole point of a brief; a page of findings above 25 is a raw dump.
_BUDGET_MIN, _BUDGET_MAX = 200, 3000
_PAGE_MAX = 25

PROTOCOL = "\n".join(
    [
        "Research protocol (go deep without burning tokens):",
        "1. open_session(goal) once. Keep the session_id and pass it to every later call. For a "
        "follow-up question, open_session(goal, resume_session_id=<id>) returns the brief of "
        "what is already verified: build on it.",
        "2. Before searching, call check_known(session_id, query). If a verified finding "
        "already answers it, use that and skip the search.",
        "3. Split the goal into small sub-questions (add_open_question). Give each to a cheap "
        "subagent with ONLY that sub-question and what it needs, never the whole thread.",
        "4. A worker searches (search_papers, search_live, or web search). For a web page, "
        'call register_source(session_id, "web", url) so the server snapshots it, then quote '
        "from it.",
        "5. A worker records each finding with record_finding(session_id, claim, quote, "
        "source, page). The quote must be copied verbatim. Only verified findings count: "
        "read 'failures' and fix the quote or page if it fails. If support.hint is false, "
        "the quote may not back the claim: rewrite the claim or find a better quote.",
        "6. Call session_brief(session_id) to see the state in a few hundred tokens. Do not "
        "re-read raw search results you already recorded.",
        "7. Mark disproved or contradicted claims with set_finding_stance (contested or "
        "ruled_out). Close questions with resolve_question.",
        "8. Stop when new searches add no verified findings. Then call session_report("
        "session_id) for the cited report; unverified claims are omitted by design.",
    ]
)


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def register_research_tools(
    mcp: FastMCP,
    ledger_factory: Callable[[], ResearchLedger],
    data_dir_factory: Callable[[], Path],
    *,
    web_registrar: Callable[..., Source] = register_web,
    paper_registrar: Callable[..., Source] = register_paper,
) -> None:
    """Add the research tools to `mcp`. Factories are lazy so importing costs nothing."""

    def ledger() -> ResearchLedger:
        return ledger_factory()

    def session_or_error(session_id: str) -> None:
        if ledger().get_session(session_id) is None:
            raise ValueError(f"unknown session_id {session_id!r}; call open_session first")

    def reply(session_id: str, tool: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Record how big this answer is, then return it. The size feeds session_stats."""
        ledger().record_usage(session_id, tool, estimate_out_chars(payload))
        return payload

    def sources_for(findings: list[Finding]) -> dict[str, Source]:
        found: dict[str, Source] = {}
        for item in findings:
            if item.source_id not in found:
                src = ledger().get_source(item.source_id)
                if src is not None:
                    found[item.source_id] = src
        return found

    def short_finding(item: Finding, sources: dict[str, Source]) -> dict[str, Any]:
        # Concept: the model's own claim text is echoed back, so it is sanitized first.
        return {
            "id": item.id,
            "claim": sanitize(item.claim),
            "source": source_tag(sources.get(item.source_id), item.page),
            "stance": item.stance,
            "verified": item.verified,
        }

    @mcp.tool(
        description="Start a research session with a goal and get a session_id. Call once at the "
        "start of a multi-step research task; pass the id to the other research tools. "
        "To CONTINUE an earlier session with a follow-up question, pass its id as "
        "resume_session_id: you get the verified-findings brief back immediately, so build on "
        "it instead of re-searching. Call the research_protocol prompt for the workflow."
    )
    def open_session(goal: str, resume_session_id: str = "") -> dict[str, Any]:
        # Concept: in the first experiment agents never called session_brief, so the memory
        # never reached them. Resuming now returns the brief in the same call, so a follow-up
        # turn starts from what is already verified without having to remember to ask.
        if resume_session_id:
            session_or_error(resume_session_id)
            payload = make_brief(resume_session_id, DEFAULT_BRIEF_TOKENS)
            payload["resumed"] = True
            payload["new_question"] = sanitize(goal)
            return reply(resume_session_id, "open_session", payload)
        try:
            session = ledger().open_session(goal)
        except LedgerError as exc:
            raise ValueError(str(exc)) from exc
        return reply(
            session.id,
            "open_session",
            {"session_id": session.id, "goal": sanitize(session.goal)},
        )

    def make_brief(session_id: str, token_budget: int) -> dict[str, Any]:
        led = ledger()
        session = led.get_session(session_id)
        assert session is not None
        supported = led.findings(session_id, verified=True, stance="supported")
        contested = led.findings(session_id, verified=True, stance="contested")
        ruled_out = led.findings(session_id, verified=True, stance="ruled_out")
        everything = supported + contested + ruled_out
        brief = build_brief(
            session,
            supported,
            contested,
            ruled_out,
            led.questions(session_id, resolved=False),
            sources_for(everything),
            _clamp(token_budget, _BUDGET_MIN, _BUDGET_MAX),
        )
        return dict(brief)

    @mcp.tool(
        description="A compact summary of the session: goal, open questions, and the VERIFIED "
        "findings so far (newest first), sized to token_budget (200-3000). Read this instead of "
        "re-reading earlier search results."
    )
    def session_brief(session_id: str, token_budget: int = DEFAULT_BRIEF_TOKENS) -> dict[str, Any]:
        session_or_error(session_id)
        return reply(session_id, "session_brief", make_brief(session_id, token_budget))

    @mcp.tool(
        description="Check whether this session already has a verified finding about a topic, "
        "BEFORE spending a search on it. Returns up to `limit` matching verified claims."
    )
    def check_known(session_id: str, query: str, limit: int = 5) -> dict[str, Any]:
        session_or_error(session_id)
        led = ledger()
        try:
            hits = led.search_claims(
                session_id, query, _clamp(limit, 1, _PAGE_MAX), verified_only=True
            )
        except LedgerError as exc:
            raise ValueError(str(exc)) from exc
        sources = sources_for(hits)
        return reply(
            session_id,
            "check_known",
            {"count": len(hits), "matches": [short_finding(h, sources) for h in hits]},
        )

    @mcp.tool(
        description="Register a source so quotes from it can be verified. kind='web': ref is an "
        "https URL; the SERVER fetches and snapshots the page (private addresses are refused) and "
        "returns a source_id like 'web:ab12...'. kind='paper': ref is an arXiv id in the corpus. "
        "The page body is never returned; quote from what you read, then call record_finding."
    )
    def register_source(session_id: str, kind: str, ref: str) -> dict[str, Any]:
        session_or_error(session_id)
        data_dir = data_dir_factory()
        try:
            if kind == "web":
                source = web_registrar(ref, data_dir)
            elif kind == "paper":
                source = paper_registrar(ref.removeprefix("paper:"), data_dir)
            else:
                raise ValueError("kind must be 'web' or 'paper'")
        except SourceError as exc:
            raise ValueError(str(exc)) from exc
        stored = ledger().add_source(source)
        return reply(
            session_id,
            "register_source",
            {
                "source_id": stored.id,
                "kind": stored.kind,
                "title": sanitize(stored.title)[:200],
                "url": stored.url,
            },
        )

    @mcp.tool(
        description="Record a claim with the quote that supports it. `source` is a source_id "
        "from register_source, or an arXiv id (e.g. 2005.11401) for a paper in the corpus (then "
        "give the 1-based `page`). The quote MUST be verbatim text from that source. The server "
        "checks it: verified=true means the quote is really there. Unverified claims are kept for "
        "audit but never appear in the brief or report; read 'failures' and fix the quote or page."
    )
    def record_finding(
        session_id: str,
        claim: str,
        quote: str,
        source: str,
        page: int | None = None,
        stance: str = "supported",
    ) -> dict[str, Any]:
        session_or_error(session_id)
        if stance not in _STANCES:
            raise ValueError(f"stance must be one of {_STANCES}")
        led = ledger()
        match = _ARXIV_ID.match(source.strip())
        try:
            if match:
                stored_source = led.add_source(paper_registrar(match.group(1), data_dir_factory()))
            else:
                found = led.get_source(source.strip())
                if found is None:
                    raise ValueError(
                        f"unknown source {source!r}: call register_source first (web) or "
                        "pass an arXiv id (paper)"
                    )
                stored_source = found
        except SourceError as exc:
            raise ValueError(str(exc)) from exc
        result = verify_finding(stored_source, page, quote, data_dir_factory())
        # Concept: the gate. `verified` comes only from verify_finding; the caller cannot pass it.
        candidate = Finding(
            session_id=session_id,
            source_id=stored_source.id,
            claim=claim.strip(),
            quote=quote.strip(),
            page=page,
            stance=cast(Stance, stance),
            verified=result.verified,
            failures=result.failures,
            created_at="",
        )
        try:
            saved, created = led.add_finding(candidate.model_copy(update={"created_at": _now()}))
        except (LedgerError, ValueError) as exc:
            raise ValueError(str(exc)) from exc
        # Concept: a hint only. It is computed from the same claim and quote, but it never feeds
        # `verified`; a False hint tells the worker to re-read its claim against the quote.
        check = check_support(claim.strip(), quote.strip())
        return reply(
            session_id,
            "record_finding",
            {
                "finding_id": saved.id,
                "verified": saved.verified,
                "failures": saved.failures,
                "duplicate": not created,
                "support": {
                    "hint": check.supported_hint,
                    "missing_numbers": check.missing_numbers,
                    "overlap": check.overlap,
                },
            },
        )

    @mcp.tool(
        description="Change a finding's stance: 'supported', 'contested' (another source "
        "disagrees) or 'ruled_out' (disproved). Use it instead of deleting; the history stays."
    )
    def set_finding_stance(session_id: str, finding_id: int, stance: str) -> dict[str, Any]:
        session_or_error(session_id)
        if stance not in _STANCES:
            raise ValueError(f"stance must be one of {_STANCES}")
        led = ledger()
        if finding_id not in {f.id for f in led.findings(session_id)}:
            raise ValueError(f"finding {finding_id} is not in this session")
        updated = led.set_stance(finding_id, cast(Stance, stance))
        return reply(
            session_id, "set_finding_stance", {"finding_id": updated.id, "stance": updated.stance}
        )

    @mcp.tool(
        description="Add a sub-question still to be answered. Duplicates of an open question are "
        "merged. Keep sub-questions small and specific so a cheap subagent can take one."
    )
    def add_open_question(session_id: str, text: str) -> dict[str, Any]:
        session_or_error(session_id)
        try:
            question = ledger().add_question(session_id, text)
        except LedgerError as exc:
            raise ValueError(str(exc)) from exc
        return reply(session_id, "add_open_question", {"question_id": question.id})

    @mcp.tool(
        description="Close an open question with a one-line resolution (what was found, or why "
        "it is not answerable)."
    )
    def resolve_question(session_id: str, question_id: int, resolution: str) -> dict[str, Any]:
        session_or_error(session_id)
        led = ledger()
        if question_id not in {q.id for q in led.questions(session_id)}:
            raise ValueError(f"question {question_id} is not in this session")
        try:
            done = led.resolve_question(question_id, sanitize(resolution)[:300])
        except LedgerError as exc:
            raise ValueError(str(exc)) from exc
        return reply(session_id, "resolve_question", {"question_id": done.id, "resolved": True})

    @mcp.tool(
        description="List findings in pages (max 25). Defaults to verified ones. Use only when "
        "session_brief says items were omitted; the brief is the cheaper read."
    )
    def get_findings(
        session_id: str,
        stance: str | None = None,
        verified_only: bool = True,
        limit: int = 10,
        offset: int = 0,
    ) -> dict[str, Any]:
        session_or_error(session_id)
        if stance is not None and stance not in _STANCES:
            raise ValueError(f"stance must be one of {_STANCES}")
        led = ledger()
        rows = led.findings(
            session_id,
            verified=True if verified_only else None,
            stance=cast(Stance, stance) if stance else None,
            limit=_clamp(limit, 1, _PAGE_MAX),
            offset=max(0, offset),
        )
        total = led.count_findings(
            session_id,
            verified=True if verified_only else None,
            stance=cast(Stance, stance) if stance else None,
        )
        sources = sources_for(rows)
        return reply(
            session_id,
            "get_findings",
            {"total": total, "findings": [short_finding(r, sources) for r in rows]},
        )

    @mcp.tool(
        description="Finish: a markdown report with numbered, cited, VERIFIED supported findings, "
        "a source list, and the gaps (unresolved questions). Unverified claims are omitted and "
        "counted. Also returns the session's approximate output size."
    )
    def session_report(session_id: str) -> dict[str, Any]:
        session_or_error(session_id)
        led = ledger()
        session = led.get_session(session_id)
        assert session is not None
        supported = led.findings(session_id, verified=True, stance="supported")
        unverified = led.count_findings(session_id, verified=False)
        markdown = build_report(
            session,
            supported,
            sources_for(supported),
            led.questions(session_id, resolved=False),
            unverified,
        )
        led.close_session(session_id)
        payload = {
            "report": markdown,
            "verified_supported": len(supported),
            "unverified_omitted": unverified,
        }
        reply(session_id, "session_report", payload)
        payload["usage"] = summarize_usage(led.usage_stats(session_id), len(supported))
        return payload

    @mcp.tool(
        description="Approximate output size of this session so far: calls, tokens (characters "
        "divided by 4, excludes your reasoning), and tokens per verified finding."
    )
    def session_stats(session_id: str) -> dict[str, Any]:
        session_or_error(session_id)
        led = ledger()
        verified = led.count_findings(session_id, verified=True)
        return summarize_usage(led.usage_stats(session_id), verified)

    @mcp.prompt(
        name="research_protocol",
        description="How to do deep, token-efficient research with the session tools.",
    )
    def research_protocol() -> str:
        return PROTOCOL


def _now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat(timespec="seconds")
