"""Tests for hot reload of the live service in the HTTP API and the MCP server.

What this checks: when the live index stamp changes, the next live request rebuilds the live
service; while the stamp is unchanged the service is reused; the frozen service is never rebuilt
because of the live stamp.
Why it matters: the daily cycle adds papers while the server runs. Without this, a running
server would keep answering from the old index until someone restarted it.
How: each factory counts how many services it built, and the stamp reader returns whatever the
test sets in a small box. No disk, no models, no network.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi.testclient import TestClient

from research_agent.api.app import create_app
from research_agent.mcp_server.server import create_server
from research_agent.service.core import PaperInfo, SearchResult
from research_agent.service.factory import LiveCorpusEmpty


class FakeService:
    """Stands in for ResearchService. Records the searches it served."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.searches = 0

    def search(self, question: str, k: int = 5, request_id: str | None = None) -> SearchResult:
        self.searches += 1
        return SearchResult(
            request_id=request_id or "none",
            question=question,
            results=[],
            citation_validity=1.0,
        )

    def list_papers(self) -> list[PaperInfo]:
        return []


class Factory:
    """A service factory that remembers every service it built, in order."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.built: list[FakeService] = []

    def __call__(self) -> FakeService:
        service = FakeService(f"{self.name}#{len(self.built) + 1}")
        self.built.append(service)
        return service


class Stamp:
    """A stamp reader whose value the test changes by hand."""

    def __init__(self, value: str | None) -> None:
        self.value = value

    def __call__(self) -> str | None:
        return self.value


# --- HTTP API ------------------------------------------------------------------------------------


def _api(live: Factory, frozen: Factory, stamp: Stamp) -> TestClient:
    return TestClient(
        create_app(
            service_factory=frozen,
            live_service_factory=live,
            live_stamp_reader=stamp,
        )
    )


def test_api_reuses_the_live_service_while_the_stamp_is_unchanged() -> None:
    live, frozen, stamp = Factory("live"), Factory("frozen"), Stamp("t1 chunks=10")
    client = _api(live, frozen, stamp)

    for _ in range(3):
        assert client.post("/search/live", json={"question": "q"}).status_code == 200

    assert len(live.built) == 1
    assert live.built[0].searches == 3


def test_api_rebuilds_the_live_service_when_the_stamp_changes() -> None:
    live, frozen, stamp = Factory("live"), Factory("frozen"), Stamp("t1 chunks=10")
    client = _api(live, frozen, stamp)
    client.post("/search/live", json={"question": "before"})

    stamp.value = "t2 chunks=14"  # the daily cycle added papers
    response = client.post("/search/live", json={"question": "after"})

    assert response.status_code == 200
    assert len(live.built) == 2
    assert live.built[0].searches == 1  # the old service served only the first request
    assert live.built[1].searches == 1  # the new one serves the request after the change


def test_api_does_not_rebuild_the_frozen_service_on_a_live_change() -> None:
    live, frozen, stamp = Factory("live"), Factory("frozen"), Stamp("t1 chunks=10")
    client = _api(live, frozen, stamp)
    client.post("/search", json={"question": "frozen"})

    stamp.value = "t2 chunks=14"
    client.post("/search/live", json={"question": "live"})
    client.post("/search", json={"question": "frozen again"})

    assert len(frozen.built) == 1
    assert frozen.built[0].searches == 2


def test_api_first_build_from_no_stamp_then_a_stamp_appears() -> None:
    # Concept: no stamp means no index yet. The factory decides (here it builds fine), and a later
    # stamp triggers one rebuild, so a server started before the first cycle picks up the index.
    live, frozen, stamp = Factory("live"), Factory("frozen"), Stamp(None)
    client = _api(live, frozen, stamp)
    client.post("/search/live", json={"question": "a"})

    stamp.value = "t1 chunks=3"
    client.post("/search/live", json={"question": "b"})

    assert len(live.built) == 2


def test_api_a_stamp_change_to_empty_index_reports_503_not_a_stale_answer() -> None:
    state: dict[str, Any] = {"empty": False}

    def live_factory() -> FakeService:
        if state["empty"]:
            raise LiveCorpusEmpty("No live papers indexed")
        return FakeService("live")

    stamp = Stamp("t1 chunks=10")
    client = TestClient(
        create_app(
            service_factory=lambda: FakeService("frozen"),
            live_service_factory=live_factory,
            live_stamp_reader=stamp,
        )
    )
    assert client.post("/search/live", json={"question": "a"}).status_code == 200

    state["empty"] = True
    stamp.value = "t2 chunks=0"
    response = client.post("/search/live", json={"question": "b"})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "live_corpus_empty"


# --- MCP server ----------------------------------------------------------------------------------


def _call(mcp: Any, name: str, args: dict[str, Any]) -> dict[str, Any]:
    out = asyncio.run(mcp.call_tool(name, args))
    structured = out[1] if isinstance(out, tuple) else out
    assert isinstance(structured, dict)
    return structured


def test_mcp_reuses_the_live_service_while_the_stamp_is_unchanged() -> None:
    live, frozen, stamp = Factory("live"), Factory("frozen"), Stamp("t1 chunks=10")
    mcp = create_server(frozen, live_service_factory=live, live_stamp_reader=stamp)

    _call(mcp, "search_live", {"question": "a"})
    _call(mcp, "search_live", {"question": "b"})

    assert len(live.built) == 1
    assert live.built[0].searches == 2


def test_mcp_rebuilds_the_live_service_when_the_stamp_changes() -> None:
    live, frozen, stamp = Factory("live"), Factory("frozen"), Stamp("t1 chunks=10")
    mcp = create_server(frozen, live_service_factory=live, live_stamp_reader=stamp)
    _call(mcp, "search_live", {"question": "a"})

    stamp.value = "t2 chunks=14"
    _call(mcp, "search_live", {"question": "b"})

    assert len(live.built) == 2
    assert live.built[1].searches == 1


def test_mcp_frozen_search_is_not_rebuilt_by_a_live_change() -> None:
    live, frozen, stamp = Factory("live"), Factory("frozen"), Stamp("t1 chunks=10")
    mcp = create_server(frozen, live_service_factory=live, live_stamp_reader=stamp)
    _call(mcp, "search_papers", {"question": "a"})

    stamp.value = "t2 chunks=14"
    _call(mcp, "search_live", {"question": "b"})
    _call(mcp, "search_papers", {"question": "c"})

    assert len(frozen.built) == 1
    assert frozen.built[0].searches == 2
