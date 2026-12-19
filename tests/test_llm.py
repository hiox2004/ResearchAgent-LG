"""Tests for the Ollama client using a fake HTTP server (no GPU, no network)."""

import httpx
import pytest
from pydantic import BaseModel

from research_agent.models.llm import LLMError, OllamaLLM


class Grade(BaseModel):
    relevant: bool
    reason: str


def _llm(handler, **kw) -> OllamaLLM:
    # MockTransport routes every request to our function instead of the network.
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OllamaLLM(model="fake", client=client, **kw)


def _reply(content: str) -> httpx.Response:
    return httpx.Response(200, json={"message": {"content": content}})


def test_returns_validated_object_and_sends_schema():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(__import__("json").loads(request.content))
        return _reply('{"relevant": true, "reason": "ok"}')

    out = _llm(handler).generate_json("sys", "usr", Grade)
    assert out == Grade(relevant=True, reason="ok")
    assert seen["options"]["temperature"] == 0
    assert "relevant" in seen["format"]["properties"]


def test_retries_after_invalid_answer_then_succeeds():
    replies = iter(['{"relevant": "maybe"}', '{"relevant": false, "reason": "no"}'])
    out = _llm(lambda r: _reply(next(replies))).generate_json("s", "u", Grade)
    assert out.relevant is False


def test_raises_after_retry_budget():
    with pytest.raises(LLMError):
        _llm(lambda r: _reply("not json"), max_attempts=2).generate_json("s", "u", Grade)


def test_http_error_is_retried_then_raised():
    with pytest.raises(LLMError):
        _llm(lambda r: httpx.Response(500), max_attempts=2).generate_json("s", "u", Grade)
