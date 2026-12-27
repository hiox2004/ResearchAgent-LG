"""Tests for the MCP server edge (mcp_server/server.py). No network, no models.

What: tool listing (both tools, with descriptions), the shape of a search result, input
validation (k clamp, question length), clear errors, and lazy service construction.
Why: an MCP client only sees the tool names, descriptions and JSON shapes, so those are the
contract to pin down. The retrieval itself is tested elsewhere; here a fake service stands in.
How it fits: calls FastMCP's in-memory list_tools/call_tool, so no stdio process is needed.
"""

import asyncio
import re
from typing import Any

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from research_agent.mcp_server.server import (
    K_MAX,
    K_MIN,
    MAX_QUESTION_CHARS,
    create_server,
)
from research_agent.schemas import Evidence
from research_agent.service.core import PaperInfo, SearchResult, VerifiedEvidence
from research_agent.service.factory import LiveCorpusEmpty

QUOTE = "Retrieval-augmented generation combines a retriever with a generator."


class FakeService:
    """Duck-types ResearchService: records calls and returns canned results."""

    def __init__(self) -> None:
        self.search_calls: list[tuple[str, int]] = []

    def search(self, question: str, k: int = 5, request_id: str | None = None) -> SearchResult:
        self.search_calls.append((question, k))
        ev = Evidence(
            chunk_id="2005.11401v4:3",
            arxiv_id="2005.11401",
            arxiv_version=4,
            page=2,
            section="Introduction",
            quote=QUOTE,
            chunk_content_hash="a" * 64,
            pdf_sha256="b" * 64,
            url="https://arxiv.org/abs/2005.11401v4",
            published="2020-05-22",
        )
        bad = ev.model_copy(update={"chunk_id": "2005.11401v4:9", "page": 5})
        rows = [
            VerifiedEvidence(evidence=ev, valid=True, failures=[]),
            VerifiedEvidence(evidence=bad, valid=False, failures=["quote not found in chunk"]),
        ]
        return SearchResult(
            request_id="req-1",
            question=question,
            results=rows,
            citation_validity=0.5,
        )

    def list_papers(self) -> list[PaperInfo]:
        return [
            PaperInfo(
                arxiv_id="2005.11401",
                arxiv_version=4,
                published="2020-05-22",
                url="https://arxiv.org/abs/2005.11401v4",
            )
        ]


def _make(service: Any | None = None) -> tuple[Any, FakeService]:
    fake = service if service is not None else FakeService()
    return create_server(lambda: fake), fake


def _call(mcp: Any, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Call a tool in memory and return its structured (dict) result."""
    out = asyncio.run(mcp.call_tool(name, args))
    # Concept: FastMCP returns (unstructured content, structured dict) for dict results.
    structured = out[1] if isinstance(out, tuple) else out
    assert isinstance(structured, dict)
    return structured


def test_both_tools_listed_with_descriptions() -> None:
    mcp, _ = _make()
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    assert set(tools) == {
        "search_papers",
        "search_live",
        "list_corpus",
        "save_note",
        "recall_notes",
        "whats_new",
        # Research harness tools (ADR 007); their behaviour is tested in test_research_tools.py.
        "open_session",
        "session_brief",
        "check_known",
        "register_source",
        "record_finding",
        "set_finding_stance",
        "add_open_question",
        "resolve_question",
        "get_findings",
        "session_report",
        "session_stats",
    }
    for tool in tools.values():
        assert tool.description and len(tool.description) > 80


def test_search_description_says_when_and_what_comes_back() -> None:
    mcp, _ = _make()
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    text = tools["search_papers"].description or ""
    for phrase in ("verbatim", "verified", "arxiv_id", "page", "citation_validity"):
        assert phrase in text
    assert "not in the returned quotes" in text


def test_search_returns_expected_shape() -> None:
    mcp, _ = _make()
    out = _call(mcp, "search_papers", {"question": "What is RAG?", "k": 3})
    assert out["request_id"] == "req-1"
    assert out["question"] == "What is RAG?"
    assert out["k_used"] == 3
    assert out["citation_validity"] == 0.5
    assert out["hit_count"] == 2
    first, second = out["hits"]
    assert first == {
        "arxiv_id": "2005.11401",
        "version": 4,
        "page": 2,
        "section": "Introduction",
        "url": "https://arxiv.org/abs/2005.11401v4",
        "published": "2020-05-22",
        "quote": QUOTE,
        "verified": True,
        "failures": [],
    }
    assert second["verified"] is False
    assert second["failures"] == ["quote not found in chunk"]
    assert "untrusted" in out["note"]


def test_quote_is_returned_verbatim() -> None:
    mcp, _ = _make()
    out = _call(mcp, "search_papers", {"question": "rag"})
    assert out["hits"][0]["quote"] == QUOTE


def test_k_defaults_to_five() -> None:
    mcp, fake = _make()
    _call(mcp, "search_papers", {"question": "rag"})
    assert fake.search_calls == [("rag", 5)]


@pytest.mark.parametrize(("given", "used"), [(0, K_MIN), (-4, K_MIN), (999, K_MAX), (7, 7)])
def test_k_is_clamped_to_range(given: int, used: int) -> None:
    mcp, fake = _make()
    out = _call(mcp, "search_papers", {"question": "rag", "k": given})
    assert fake.search_calls == [("rag", used)]
    assert out["k_used"] == used


def test_question_is_trimmed_before_search() -> None:
    mcp, fake = _make()
    _call(mcp, "search_papers", {"question": "   what is rag?  "})
    assert fake.search_calls == [("what is rag?", 5)]


@pytest.mark.parametrize("bad", ["", "   \n\t "])
def test_empty_question_is_an_error(bad: str) -> None:
    mcp, fake = _make()
    with pytest.raises(ToolError, match="question must not be empty"):
        asyncio.run(mcp.call_tool("search_papers", {"question": bad}))
    assert fake.search_calls == []


def test_too_long_question_is_an_error() -> None:
    mcp, fake = _make()
    too_long = "x" * (MAX_QUESTION_CHARS + 1)
    with pytest.raises(ToolError, match=f"limit is {MAX_QUESTION_CHARS}"):
        asyncio.run(mcp.call_tool("search_papers", {"question": too_long}))
    assert fake.search_calls == []


def test_question_at_the_limit_is_accepted() -> None:
    mcp, fake = _make()
    _call(mcp, "search_papers", {"question": "x" * MAX_QUESTION_CHARS})
    assert len(fake.search_calls) == 1


def test_list_corpus_shape() -> None:
    mcp, _ = _make()
    out = _call(mcp, "list_corpus", {})
    assert out["count"] == 1
    assert out["papers"] == [
        {
            "arxiv_id": "2005.11401",
            "version": 4,
            "published": "2020-05-22",
            "url": "https://arxiv.org/abs/2005.11401v4",
        }
    ]


def test_service_is_built_lazily_and_once() -> None:
    builds: list[int] = []
    fake = FakeService()

    def factory() -> FakeService:
        builds.append(1)
        return fake

    mcp = create_server(factory)
    assert builds == []  # server start must not build the service
    _call(mcp, "list_corpus", {})
    _call(mcp, "search_papers", {"question": "rag"})
    assert builds == [1]


def test_factory_failure_gives_a_fix_hint() -> None:
    def broken() -> FakeService:
        raise FileNotFoundError("corpus_manifest.json")

    mcp = create_server(broken)
    with pytest.raises(ToolError, match="Build the corpus, chunks and index first"):
        asyncio.run(mcp.call_tool("list_corpus", {}))


def test_unknown_tool_is_an_error() -> None:
    mcp, _ = _make()
    with pytest.raises(ToolError, match="Unknown tool"):
        asyncio.run(mcp.call_tool("delete_everything", {}))


def test_search_requires_question_argument() -> None:
    mcp, _ = _make()
    with pytest.raises(ToolError):
        asyncio.run(mcp.call_tool("search_papers", {}))


def test_notes_round_trip_and_whats_new_without_feed(tmp_path: Any) -> None:
    mcp = create_server(lambda: FakeService(), notes_path=tmp_path / "n.db", live_dir=tmp_path)
    saved = _call(mcp, "save_note", {"text": "use hybrid plus rerank", "tags": ["rag"]})
    assert saved["saved"] is True
    found = _call(mcp, "recall_notes", {"query": "hybrid"})
    assert found["count"] == 1
    assert _call(mcp, "whats_new", {})["count"] == 0


# --- Live corpus: search_live ------------------------------------------------------------------

LIVE_EMPTY_MESSAGE = "No live papers indexed: run scripts/update_live.py then scripts/index_live.py"


class FakeLiveService(FakeService):
    """Stands in for the live ResearchService. Same contract, its own call log."""


def _make_live(
    live: FakeLiveService | None = None,
    frozen: FakeService | None = None,
) -> tuple[Any, FakeService, FakeLiveService]:
    frozen_fake = frozen if frozen is not None else FakeService()
    live_fake = live if live is not None else FakeLiveService()
    mcp = create_server(lambda: frozen_fake, live_service_factory=lambda: live_fake)
    return mcp, frozen_fake, live_fake


def test_search_live_returns_the_same_fields_as_search_papers() -> None:
    mcp, frozen, live = _make_live()
    frozen_out = _call(mcp, "search_papers", {"question": "What is new?", "k": 3})
    live_out = _call(mcp, "search_live", {"question": "What is new?", "k": 3})
    # Same keys, same hit formatting, same verified flag and failure reasons.
    assert set(live_out) == set(frozen_out)
    assert live_out["hits"] == frozen_out["hits"]
    assert live_out["hits"][1]["verified"] is False
    assert live_out["hits"][1]["failures"] == ["quote not found in chunk"]
    assert live_out["hits"][0]["quote"] == QUOTE
    assert "untrusted" in live_out["note"]
    assert live_out["k_used"] == 3
    assert live.search_calls == [("What is new?", 3)]


def test_search_live_does_not_touch_the_frozen_service() -> None:
    mcp, frozen, live = _make_live()
    _call(mcp, "search_live", {"question": "rag"})
    assert frozen.search_calls == []
    assert live.search_calls == [("rag", 5)]


def test_search_live_clamps_k_and_trims_the_question() -> None:
    mcp, _, live = _make_live()
    out = _call(mcp, "search_live", {"question": "   new rag  ", "k": 999})
    assert out["k_used"] == K_MAX
    assert live.search_calls == [("new rag", K_MAX)]


@pytest.mark.parametrize("bad", ["", "   \n\t "])
def test_search_live_empty_question_is_an_error(bad: str) -> None:
    mcp, _, live = _make_live()
    with pytest.raises(ToolError, match="question must not be empty"):
        asyncio.run(mcp.call_tool("search_live", {"question": bad}))
    assert live.search_calls == []


def test_search_live_too_long_question_is_an_error() -> None:
    mcp, _, live = _make_live()
    with pytest.raises(ToolError, match=f"limit is {MAX_QUESTION_CHARS}"):
        asyncio.run(mcp.call_tool("search_live", {"question": "x" * (MAX_QUESTION_CHARS + 1)}))
    assert live.search_calls == []


def test_search_live_requires_question_argument() -> None:
    mcp, _, _ = _make_live()
    with pytest.raises(ToolError):
        asyncio.run(mcp.call_tool("search_live", {}))


def test_search_live_empty_corpus_is_a_tool_error_with_the_message() -> None:
    def empty() -> FakeLiveService:
        raise LiveCorpusEmpty(LIVE_EMPTY_MESSAGE)

    mcp = create_server(lambda: FakeService(), live_service_factory=empty)
    with pytest.raises(ToolError, match=re.escape(LIVE_EMPTY_MESSAGE)):
        asyncio.run(mcp.call_tool("search_live", {"question": "anything"}))


def test_search_live_service_is_built_lazily_and_once() -> None:
    builds: list[int] = []
    live = FakeLiveService()

    def factory() -> FakeLiveService:
        builds.append(1)
        return live

    mcp = create_server(lambda: FakeService(), live_service_factory=factory)
    assert builds == []  # server start must not build the live service
    _call(mcp, "list_corpus", {})  # frozen tools never build the live service
    assert builds == []
    _call(mcp, "search_live", {"question": "rag"})
    _call(mcp, "search_live", {"question": "rag again"})
    assert builds == [1]
