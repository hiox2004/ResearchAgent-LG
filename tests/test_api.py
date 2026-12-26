"""Tests for the HTTP API. They run offline: a fake service replaces the real index and models.

Why: the API is a thin edge, so its tests check the edge only. Does each endpoint return the
right shape? Does every error use the same shape? Does a request id travel from the header to
the service? Does a failure leak nothing internal? None of this needs the corpus or the models.

How: `FastAPI.testclient.TestClient` sends requests straight into the app in memory, with no
real network. The fake service records what it was called with.
"""

import time
from collections.abc import Callable
from typing import Any

import pytest
import structlog
from fastapi.testclient import TestClient

from research_agent.api.app import DEFAULT_REQUEST_TIMEOUT_S, TIMEOUT_ENV_VAR, create_app
from research_agent.service.core import PaperInfo, SearchResult
from research_agent.service.factory import LiveCorpusEmpty


class FakeService:
    """Stands in for ResearchService. It records calls so tests can check what arrived."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.search_calls: list[tuple[str, int, str | None]] = []
        # Concept: the fake reads the log context while it runs. This proves the middleware
        # bound the request id, so deep code (like the retriever) would log it too.
        self.logged_request_ids: list[object] = []

    def search(self, question: str, k: int = 5, request_id: str | None = None) -> SearchResult:
        if self.delay_s:
            time.sleep(self.delay_s)  # simulates a slow retrieval, to test the timeout
        self.search_calls.append((question, k, request_id))
        self.logged_request_ids.append(structlog.contextvars.get_contextvars().get("request_id"))
        return SearchResult(
            request_id=request_id or "none",
            question=question,
            results=[],
            citation_validity=1.0,
        )

    def list_papers(self) -> list[PaperInfo]:
        return [
            PaperInfo(
                arxiv_id="2401.00001",
                arxiv_version=1,
                published="2024-01-01",
                url="https://arxiv.org/abs/2401.00001v1",
            )
        ]


class BrokenService(FakeService):
    """Fails with a message that must never reach the client."""

    def search(self, question: str, k: int = 5, request_id: str | None = None) -> SearchResult:
        raise RuntimeError("secret internal detail at /srv/private/index.bin")


def _client(service: Any) -> TestClient:
    # Concept: the factory returns the same object every time, like a real built service would.
    return TestClient(create_app(service_factory=lambda: service))


def _assert_error_shape(body: dict[str, Any], code: str) -> None:
    """Every error must have exactly this shape and nothing more."""
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "request_id"}
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str)
    assert body["error"]["message"]


def test_health_is_cheap_and_does_not_build_the_service() -> None:
    builds: list[int] = []

    def factory() -> FakeService:
        builds.append(1)
        return FakeService()

    client = TestClient(create_app(service_factory=factory))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service_ready": False}
    assert builds == []  # health must not trigger the heavy build


def test_papers_lists_the_corpus() -> None:
    client = _client(FakeService())
    response = client.get("/papers")
    assert response.status_code == 200
    papers = response.json()
    assert papers[0]["arxiv_id"] == "2401.00001"
    assert papers[0]["url"] == "https://arxiv.org/abs/2401.00001v1"


def test_search_happy_path_returns_the_service_result() -> None:
    fake = FakeService()
    client = _client(fake)
    response = client.post("/search", json={"question": "What is RAG?", "k": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "What is RAG?"
    assert body["citation_validity"] == 1.0
    assert fake.search_calls[0][:2] == ("What is RAG?", 3)


def test_search_defaults_k_to_five() -> None:
    fake = FakeService()
    client = _client(fake)
    assert client.post("/search", json={"question": "hello"}).status_code == 200
    assert fake.search_calls[0][1] == 5


def test_request_id_is_generated_echoed_and_passed_to_service() -> None:
    fake = FakeService()
    client = _client(fake)
    response = client.post("/search", json={"question": "hello"})
    rid = response.headers["X-Request-ID"]
    # uuid4().hex is 32 lowercase hex characters
    assert len(rid) == 32
    assert all(c in "0123456789abcdef" for c in rid)
    assert response.json()["request_id"] == rid
    assert fake.search_calls[0][2] == rid


def test_incoming_request_id_is_kept() -> None:
    fake = FakeService()
    client = _client(fake)
    response = client.post(
        "/search", json={"question": "hello"}, headers={"X-Request-ID": "gateway-abc.123"}
    )
    assert response.headers["X-Request-ID"] == "gateway-abc.123"
    assert fake.search_calls[0][2] == "gateway-abc.123"


def test_unsafe_incoming_request_id_is_replaced() -> None:
    client = _client(FakeService())
    # Spaces and symbols are not allowed, so the server makes a fresh id instead.
    response = client.get("/health", headers={"X-Request-ID": "bad id with spaces!"})
    rid = response.headers["X-Request-ID"]
    assert rid != "bad id with spaces!"
    assert len(rid) == 32


def test_request_id_is_bound_to_logging_during_the_search() -> None:
    fake = FakeService()
    client = _client(fake)
    response = client.post("/search", json={"question": "hello"})
    assert fake.logged_request_ids == [response.headers["X-Request-ID"]]


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "x" * 1001},
        {"question": "hi", "k": 0},
        {"question": "hi", "k": 21},
        {},
    ],
)
def test_validation_errors_use_the_error_shape(payload: dict[str, Any]) -> None:
    fake = FakeService()
    client = _client(fake)
    response = client.post("/search", json=payload)
    assert response.status_code == 422
    _assert_error_shape(response.json(), "invalid_request")
    assert fake.search_calls == []  # bad input never reaches the service


def test_malformed_json_is_a_validation_error() -> None:
    client = _client(FakeService())
    response = client.post(
        "/search", content=b"{not json", headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    _assert_error_shape(response.json(), "invalid_request")


def test_unknown_path_uses_the_error_shape() -> None:
    client = _client(FakeService())
    response = client.get("/nope")
    assert response.status_code == 404
    _assert_error_shape(response.json(), "not_found")


def test_unexpected_exception_is_500_without_stack_trace() -> None:
    client = _client(BrokenService())
    # Default TestClient would re-raise server errors. The middleware catches it first, so the
    # client receives a normal 500 response.
    response = client.post("/search", json={"question": "hello"})
    assert response.status_code == 500
    _assert_error_shape(response.json(), "internal_error")
    text = response.text
    assert "secret internal detail" not in text
    assert "Traceback" not in text
    assert "RuntimeError" not in text
    assert response.json()["error"]["request_id"] == response.headers["X-Request-ID"]


def test_factory_failure_gives_503_for_search_and_papers() -> None:
    def factory() -> FakeService:
        raise RuntimeError("index file missing at /srv/private")

    client = TestClient(create_app(service_factory=factory))
    for response in (
        client.post("/search", json={"question": "hello"}),
        client.get("/papers"),
    ):
        assert response.status_code == 503
        _assert_error_shape(response.json(), "service_unavailable")
        assert "/srv/private" not in response.text

    # Health still answers, and says the service is not ready.
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["service_ready"] is False


def test_service_is_built_once_and_reused() -> None:
    builds: list[int] = []

    def factory() -> FakeService:
        builds.append(1)
        return FakeService()

    client = TestClient(create_app(service_factory=factory))
    client.post("/search", json={"question": "one"})
    client.post("/search", json={"question": "two"})
    assert len(builds) == 1


def test_slow_search_gives_504_timeout() -> None:
    client = TestClient(
        create_app(service_factory=lambda: FakeService(delay_s=0.5), request_timeout_s=0.05)
    )
    response = client.post("/search", json={"question": "slow"})
    assert response.status_code == 504
    _assert_error_shape(response.json(), "timeout")


def test_timeout_default_comes_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(TIMEOUT_ENV_VAR, raising=False)
    assert create_app(service_factory=FakeService).state.request_timeout_s == (
        DEFAULT_REQUEST_TIMEOUT_S
    )
    monkeypatch.setenv(TIMEOUT_ENV_VAR, "7")
    assert create_app(service_factory=FakeService).state.request_timeout_s == 7.0


# --- Live corpus: POST /search/live -------------------------------------------------------------

LIVE_EMPTY_MESSAGE = "No live papers indexed: run scripts/update_live.py then scripts/index_live.py"


class FakeLiveService(FakeService):
    """Stands in for the live ResearchService. Same contract, separate call log."""


def _live_client(
    live_factory: Callable[[], Any],
    service_factory: Callable[[], Any] | None = None,
) -> TestClient:
    return TestClient(
        create_app(
            service_factory=service_factory or (lambda: FakeService()),
            live_service_factory=live_factory,
        )
    )


def test_live_search_happy_path_returns_the_same_shape_as_search() -> None:
    live = FakeLiveService()
    frozen = FakeService()
    client = _live_client(lambda: live, lambda: frozen)
    response = client.post("/search/live", json={"question": "What is new?", "k": 3})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"request_id", "question", "results", "citation_validity"}
    assert body["question"] == "What is new?"
    assert live.search_calls[0][:2] == ("What is new?", 3)
    # The frozen corpus is a different service and must not be touched by a live search.
    assert frozen.search_calls == []


def test_frozen_search_does_not_touch_the_live_service() -> None:
    live = FakeLiveService()
    frozen = FakeService()
    client = _live_client(lambda: live, lambda: frozen)
    assert client.post("/search", json={"question": "frozen"}).status_code == 200
    assert live.search_calls == []
    assert len(frozen.search_calls) == 1


def test_live_corpus_empty_gives_503_with_the_clear_message() -> None:
    def empty() -> FakeService:
        raise LiveCorpusEmpty(LIVE_EMPTY_MESSAGE)

    client = _live_client(empty)
    response = client.post("/search/live", json={"question": "anything"})
    assert response.status_code == 503
    _assert_error_shape(response.json(), "live_corpus_empty")
    assert response.json()["error"]["message"] == LIVE_EMPTY_MESSAGE
    # The frozen search is unaffected by an empty live corpus.
    assert client.get("/health").json()["service_ready"] is False


def test_live_corpus_empty_is_not_cached_so_indexing_takes_effect() -> None:
    # Concept: an empty live corpus is not an outage, so nothing is cached. After someone runs
    # the indexer, the next request builds the live service again and succeeds.
    attempts: list[int] = []
    live = FakeLiveService()

    def factory() -> FakeService:
        attempts.append(1)
        if len(attempts) == 1:
            raise LiveCorpusEmpty(LIVE_EMPTY_MESSAGE)
        return live

    client = _live_client(factory)
    assert client.post("/search/live", json={"question": "x"}).status_code == 503
    assert client.post("/search/live", json={"question": "x"}).status_code == 200
    assert len(attempts) == 2
    assert client.post("/search/live", json={"question": "y"}).status_code == 200
    assert len(attempts) == 2  # built once, then reused


def test_other_live_build_failures_are_generic_503_without_internals() -> None:
    def broken() -> FakeService:
        raise RuntimeError("bad manifest at /srv/private/live")

    client = _live_client(broken)
    response = client.post("/search/live", json={"question": "x"})
    assert response.status_code == 503
    _assert_error_shape(response.json(), "service_unavailable")
    assert "/srv/private" not in response.text


def test_live_request_id_is_generated_echoed_and_passed_to_service() -> None:
    live = FakeLiveService()
    client = _live_client(lambda: live)
    response = client.post("/search/live", json={"question": "hello"})
    rid = response.headers["X-Request-ID"]
    assert len(rid) == 32
    assert response.json()["request_id"] == rid
    assert live.search_calls[0][2] == rid


def test_live_incoming_request_id_is_kept() -> None:
    live = FakeLiveService()
    client = _live_client(lambda: live)
    response = client.post(
        "/search/live", json={"question": "hello"}, headers={"X-Request-ID": "gateway-live.1"}
    )
    assert response.headers["X-Request-ID"] == "gateway-live.1"
    assert live.search_calls[0][2] == "gateway-live.1"


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "x" * 1001},
        {"question": "hi", "k": 0},
        {"question": "hi", "k": 21},
        {},
    ],
)
def test_live_validation_errors_match_search(payload: dict[str, Any]) -> None:
    live = FakeLiveService()
    client = _live_client(lambda: live)
    response = client.post("/search/live", json=payload)
    assert response.status_code == 422
    _assert_error_shape(response.json(), "invalid_request")
    assert live.search_calls == []  # bad input never reaches the live service


def test_live_search_defaults_k_to_five() -> None:
    live = FakeLiveService()
    client = _live_client(lambda: live)
    assert client.post("/search/live", json={"question": "hello"}).status_code == 200
    assert live.search_calls[0][1] == 5


def test_live_service_is_built_once_and_reused() -> None:
    builds: list[int] = []
    live = FakeLiveService()

    def factory() -> FakeService:
        builds.append(1)
        return live

    client = _live_client(factory)
    client.post("/search/live", json={"question": "one"})
    client.post("/search/live", json={"question": "two"})
    assert len(builds) == 1
