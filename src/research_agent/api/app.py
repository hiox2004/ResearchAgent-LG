"""FastAPI application factory for the research agent's HTTP API.

What: `create_app()` returns a FastAPI app with four endpoints (GET /health, GET /papers,
POST /search, and POST /search/live for recently added papers), a middleware that gives every
request an id, and one error shape for every failure.

Why: the HTTP edge must stay thin and predictable. Three things need care here: the sync
retrieval code must not block the event loop, one slow question must not hang a connection
forever, and an internal error must never leak a stack trace to the caller.

How it fits: the service is built by `service_factory` (default: service/factory.py's
build_service) the first time it is needed, then kept on `app.state` for later requests.
The app never calls an LLM and never writes an answer: it returns the verified evidence that
ResearchService produces.
"""

import asyncio
import os
import re
import threading
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar
from uuid import uuid4

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response

from research_agent.config import settings
from research_agent.live.cycle import read_stamp
from research_agent.observability.logs import bind_request_id, get_logger
from research_agent.service.core import PaperInfo, ResearchService, SearchResult
from research_agent.service.factory import LiveCorpusEmpty, build_live_service, build_service

log = get_logger(__name__)

# Concept: a request id is a label that follows one request through every log line. Clients
# may send their own (for example from a gateway), so we accept it only if it is short and
# made of safe characters. A value full of spaces or newlines would otherwise end up in our
# logs and response headers unchanged.
REQUEST_ID_HEADER = "X-Request-ID"
_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")

# Concept: a timeout stops the caller waiting forever. The default is 60 seconds, and it can
# be changed with the environment variable API_REQUEST_TIMEOUT_S without editing code.
TIMEOUT_ENV_VAR = "API_REQUEST_TIMEOUT_S"
DEFAULT_REQUEST_TIMEOUT_S = 60.0

# Maps HTTP status codes raised by Starlette (for example 404 for an unknown path) to the
# error codes of our shape. Any status not listed becomes "http_error".
_HTTP_ERROR_CODES = {404: "not_found", 405: "method_not_allowed"}

# Concept: the reader of the live index stamp. Production reads data/live/index_stamp.txt; a test
# passes a function that returns whatever stamp it wants, so the "index changed" case is easy to
# simulate without touching disk.
LiveStampReader = Callable[[], str | None]


def _default_live_stamp() -> str | None:
    return read_stamp(settings.data_dir)


T = TypeVar("T")


class SearchRequest(BaseModel):
    """The JSON body of POST /search. Pydantic checks the limits before our code runs."""

    # Concept: Field(min_length, max_length, ge, le) are validation rules. A violation becomes
    # a 422 response with a readable message, so the service never receives a bad question.
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)


class ApiError(Exception):
    """An error with a known HTTP status and code. Raised in our code, rendered by one handler."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _timeout_from_env() -> float:
    """Read the timeout from the environment. A bad value fails at startup, not per request."""
    raw = os.environ.get(TIMEOUT_ENV_VAR)
    return float(raw) if raw else DEFAULT_REQUEST_TIMEOUT_S


def _accept_or_make_request_id(incoming: str | None) -> str:
    """Keep a valid incoming id, otherwise make a new one (uuid4 gives 32 random hex chars)."""
    if incoming and _REQUEST_ID_RE.fullmatch(incoming):
        return incoming
    return uuid4().hex


def _request_id(request: Request) -> str:
    """The id the middleware stored for this request. The fallback only runs if it is missing."""
    return getattr(request.state, "request_id", None) or uuid4().hex


def _error_response(status_code: int, code: str, message: str, request_id: str) -> JSONResponse:
    """The one error shape every failure uses: {"error": {code, message, request_id}}."""
    # Concept: the request id is in the body as well as the header, so a user who copies the
    # error message can give us the id, and we can find the matching log lines.
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "request_id": request_id}},
        headers={REQUEST_ID_HEADER: request_id},
    )


def _get_or_build_service(app: FastAPI, live: bool = False) -> ResearchService:
    """Return the shared service for the frozen (default) or live corpus, building it on first use.

    Runs in a worker thread.
    """
    # Concept: two slots, two locks. The frozen and live services are built independently, so
    # a slow live build never holds up a frozen search, and each one is built at most once.
    lock = app.state.live_build_lock if live else app.state.build_lock
    # Concept: a lock. Two requests can arrive at the same moment before the service exists.
    # The lock makes the second one wait, so the expensive build runs only once.
    with lock:
        stamp: str | None = None
        if live:
            # Concept: hot reload. The live index can change while the server runs (the daily
            # cycle adds papers). Each request reads the small stamp file. If it differs from the
            # stamp seen when the live service was built, the cached service is dropped and built
            # again. The frozen service below is never checked, so it is cached as before.
            stamp = app.state.live_stamp_reader()
            if app.state.live_service is not None and stamp != app.state.live_built_stamp:
                log.info("live_service_reload", old=app.state.live_built_stamp, new=stamp)
                app.state.live_service = None
        current = app.state.live_service if live else app.state.service
        if current is None:
            factory = app.state.live_service_factory if live else app.state.service_factory
            try:
                current = factory()
            except LiveCorpusEmpty as exc:
                # Not an outage: nothing has been indexed yet. The message says what to run.
                # Nothing is cached, so the next request tries again after indexing.
                raise ApiError(503, "live_corpus_empty", str(exc)) from exc
            except Exception as exc:
                # The traceback goes to the server log only. The client gets a short message.
                log.exception("service_build_failed", live=live)
                raise ApiError(
                    503, "service_unavailable", "The search service is not ready. Try again later."
                ) from exc
            if live:
                app.state.live_service = current
                # Concept: the stamp is read before the build starts. If the index changes during
                # the build, the stored stamp is already old, so the next request rebuilds again.
                app.state.live_built_stamp = stamp
            else:
                app.state.service = current
        return current  # type: ignore[no-any-return]


async def _run_service(
    request: Request, call: Callable[[ResearchService], T], live: bool = False
) -> T:
    """Build (if needed) and call the service, in a worker thread, under the request timeout."""
    app = request.app
    timeout: float = app.state.request_timeout_s

    async def work() -> T:
        # Concept: the service is synchronous (retrieval and models are blocking code). Calling
        # it directly inside an `async def` would freeze the event loop, so every other request
        # would wait too. run_in_threadpool moves the blocking call to a worker thread.
        service = await run_in_threadpool(_get_or_build_service, app, live)
        return await run_in_threadpool(call, service)

    try:
        # Concept: asyncio.wait_for stops waiting after `timeout` seconds and raises TimeoutError.
        # Design note: a thread cannot be killed from outside, so the worker thread keeps going
        # until its work finishes. The caller gets a fast 504, and the finished result is still
        # kept for later use (a slow first build finishes in the background and is then reused).
        return await asyncio.wait_for(work(), timeout=timeout)
    except TimeoutError as exc:
        log.warning("request_timeout", timeout_s=timeout)
        raise ApiError(
            504, "timeout", f"The request took longer than {timeout:g} seconds."
        ) from exc


async def _api_error_handler(request: Request, exc: Any) -> JSONResponse:
    return _error_response(exc.status_code, exc.code, exc.message, _request_id(request))


async def _validation_handler(request: Request, exc: Any) -> JSONResponse:
    # Concept: exc.errors() lists every problem with its location, such as ("body", "k").
    # The message names the field and the rule. It never echoes the bad input back.
    parts = []
    for err in exc.errors():
        field = ".".join(str(p) for p in err["loc"][1:]) or "body"
        parts.append(f"{field}: {err['msg']}")
    return _error_response(422, "invalid_request", "; ".join(parts), _request_id(request))


async def _http_handler(request: Request, exc: Any) -> JSONResponse:
    code = _HTTP_ERROR_CODES.get(exc.status_code, "http_error")
    message = exc.detail if isinstance(exc.detail, str) else "The request failed."
    return _error_response(exc.status_code, code, message, _request_id(request))


def create_app(
    service_factory: Callable[[], ResearchService] = build_service,
    request_timeout_s: float | None = None,
    live_service_factory: Callable[[], ResearchService] = build_live_service,
    live_stamp_reader: LiveStampReader = _default_live_stamp,
) -> FastAPI:
    """Build the app. Tests pass fake factories; production uses the real builders."""
    # Concept: an application factory is a function that returns a new app each time. Tests can
    # create many apps with different fakes, and nothing is shared between them except what
    # each one stores on its own `app.state`.
    app = FastAPI(title="Research agent API", version="0.1.0")
    app.state.service_factory = service_factory
    app.state.service = None  # built lazily on the first request that needs it
    app.state.build_lock = threading.Lock()
    # Concept: the live corpus is a second, separately built service with its own lock, so the
    # frozen /search and the live /search/live never wait on each other's build.
    app.state.live_service_factory = live_service_factory
    app.state.live_service = None
    app.state.live_build_lock = threading.Lock()
    # Concept: the stamp the live service was built from. None until the first build.
    app.state.live_stamp_reader = live_stamp_reader
    app.state.live_built_stamp = None
    app.state.request_timeout_s = (
        request_timeout_s if request_timeout_s is not None else _timeout_from_env()
    )

    app.add_exception_handler(ApiError, _api_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_handler)
    app.add_exception_handler(StarletteHTTPException, _http_handler)

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # Concept: middleware wraps every request, so it is the one place that sees all of them,
        # including 404s and 422s. It sets the id before anything else runs.
        rid = _accept_or_make_request_id(request.headers.get(REQUEST_ID_HEADER))
        # Concept: bind_request_id stores the id in a context variable. Every log line written
        # while this request runs (even deep inside the service) carries it automatically.
        bind_request_id(rid)
        request.state.request_id = rid
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            # Concept: this is the safety net for errors nothing else caught. The full traceback
            # is written to the server log. The client gets a generic message and the id, so
            # internal details (file paths, library errors) never reach the caller.
            log.exception("unhandled_error", path=request.url.path)
            response = _error_response(500, "internal_error", "An unexpected error occurred.", rid)
        response.headers[REQUEST_ID_HEADER] = rid
        log.info(
            "request_finished",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        # Clear the context so the next request on this worker starts clean.
        structlog.contextvars.clear_contextvars()
        return response

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        # Concept: a health check answers "is the process up?" quickly. It does not build the
        # service or touch the index. It only reports whether the service has been built yet.
        return {"status": "ok", "service_ready": request.app.state.service is not None}

    @app.get("/papers", response_model=list[PaperInfo])
    async def papers(request: Request) -> list[PaperInfo]:
        return await _run_service(request, lambda service: service.list_papers())

    @app.post("/search", response_model=SearchResult)
    async def search(body: SearchRequest, request: Request) -> SearchResult:
        # The id the middleware chose is passed to the service, so the evidence pack and the
        # log lines carry the same id that the client sees in the X-Request-ID header.
        rid = _request_id(request)
        return await _run_service(
            request,
            lambda service: service.search(body.question, body.k, rid),
        )

    @app.post("/search/live", response_model=SearchResult)
    async def search_live(body: SearchRequest, request: Request) -> SearchResult:
        # Concept: the same body, the same response and the same id handling as /search. The only
        # difference is which corpus is searched: recently added papers, not the frozen eval set.
        rid = _request_id(request)
        return await _run_service(
            request,
            lambda service: service.search(body.question, body.k, rid),
            live=True,
        )

    return app
