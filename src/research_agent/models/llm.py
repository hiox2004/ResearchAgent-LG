"""A thin client for a local LLM served by Ollama.

What: `LLM` (a Protocol: one method, `generate_json`) and `OllamaLLM`, which implements it
over plain HTTP. Why: the graph nodes (route, grade, rewrite) need small, machine-readable
answers from a 3B model, not free text. Ollama can force the output to match a JSON schema
(`format=<schema>`, a form of constrained decoding: the sampler is only allowed to emit
tokens that keep the output valid), and we then validate it again with pydantic, because
"the server said it is valid" is not a guarantee we want to depend on. How it fits: nodes
depend on the `LLM` protocol, so tests use a fake and never need a GPU or a network
(the same pattern as `Embedder`).

Design choices worth knowing:
- temperature 0: the same prompt gives the same answer, which makes evals repeatable.
- Retries: a 3B model sometimes emits an answer that fails validation. We retry a few
  times, then raise. Failing loudly beats silently grading a chunk with a made-up default.
- Long first-call timeout: the first request after idle loads the model into VRAM
  (about 15 s measured), later calls take about a second.
"""

import json
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from research_agent.config import settings

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The model could not produce a valid answer within the retry budget."""


class LLM(Protocol):
    # Recorded in run manifests so a result can be tied to the exact model that made it.
    model: str

    def generate_json(self, system: str, user: str, schema: type[T]) -> T:
        """Ask for an answer shaped like `schema` and return it validated."""
        ...


class OllamaLLM:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        max_attempts: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model or settings.llm_model
        self._base_url = (base_url or settings.ollama_url).rstrip("/")
        self._max_attempts = max_attempts
        # Injectable client: tests pass one built on httpx.MockTransport.
        self._client = client or httpx.Client(timeout=timeout)

    def generate_json(self, system: str, user: str, schema: type[T]) -> T:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0},
            # Constrained decoding: the JSON schema generated from the pydantic class.
            "format": schema.model_json_schema(),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        last_error: Exception | None = None
        for _ in range(self._max_attempts):
            try:
                response = self._client.post(f"{self._base_url}/api/chat", json=payload)
                response.raise_for_status()
                content = response.json()["message"]["content"]
                # model_validate_json parses AND checks types/required fields in one step.
                return schema.model_validate_json(content)
            except (httpx.HTTPError, KeyError, json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
        raise LLMError(
            f"{self.model} gave no valid {schema.__name__} after {self._max_attempts} tries: "
            f"{last_error}"
        )
