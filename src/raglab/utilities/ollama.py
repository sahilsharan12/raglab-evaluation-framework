"""Synchronous client for Ollama's native generation and embedding APIs."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic
from types import TracebackType
from typing import Annotated, Self

import httpx
from pydantic import BaseModel, Field, FiniteFloat, ValidationError

from raglab.config import OllamaConfig
from raglab.schemas import CallTrace, ExecutionTrace


class OllamaError(RuntimeError):
    """An Ollama request failed or returned an invalid response."""


_budget: ContextVar[tuple[float, int, ExecutionTrace] | None] = ContextVar(
    "budget", default=None
)


@contextmanager
def execution_budget(seconds: float, max_llm_calls: int, trace: ExecutionTrace):
    token = _budget.set((monotonic() + seconds, max_llm_calls, trace))
    try:
        yield
        check_deadline()
    finally:
        _budget.reset(token)


class RunBudgetExceeded(OllamaError):
    """An outer experiment time or inference budget was exhausted."""


class RunBudget:
    def __init__(self, seconds: float | None, max_calls: int | None):
        self.deadline = monotonic() + seconds if seconds is not None else None
        self.max_calls = max_calls
        self.calls = 0


_run_budget: ContextVar[RunBudget | None] = ContextVar("run_budget", default=None)


@contextmanager
def run_budget(seconds: float | None, max_calls: int | None):
    budget = RunBudget(seconds, max_calls)
    token = _run_budget.set(budget)
    try:
        yield budget
    finally:
        _run_budget.reset(token)


def check_deadline() -> float | None:
    budget = _budget.get()
    outer = _run_budget.get()
    now = monotonic()
    overall = outer.deadline - now if outer and outer.deadline is not None else None
    if overall is not None and overall <= 0:
        raise RunBudgetExceeded("Experiment wall-time budget exhausted")
    if budget is None:
        return overall
    remaining = budget[0] - now
    if remaining <= 0:
        raise OllamaError("Pipeline execution deadline exceeded")
    return min(remaining, overall) if overall is not None else remaining


@contextmanager
def local_embedding_call():
    budget = _budget.get()
    trace = budget[2] if budget else None
    started = monotonic()
    if trace:
        trace.embedding_calls += 1
    try:
        check_deadline()
        yield
        check_deadline()
    finally:
        if trace:
            trace.calls.append(
                CallTrace(
                    stage="embedding",
                    latency_ms=(monotonic() - started) * 1000,
                )
            )


class OllamaGeneration(BaseModel):
    response: str
    done: bool
    total_duration: int | None = Field(default=None, ge=0)
    load_duration: int | None = Field(default=None, ge=0)
    prompt_eval_duration: int | None = Field(default=None, ge=0)
    eval_duration: int | None = Field(default=None, ge=0)
    prompt_eval_count: int | None = Field(default=None, ge=0)
    eval_count: int | None = Field(default=None, ge=0)


_Vector = Annotated[list[FiniteFloat], Field(min_length=1)]


class _EmbeddingResponse(BaseModel):
    embeddings: list[_Vector]


class OllamaClient:
    """Reuse HTTP connections across requests and close them on context exit."""

    def __init__(
        self, config: OllamaConfig, *, transport: httpx.BaseTransport | None = None
    ) -> None:
        self.config = config
        self._client = httpx.Client(
            base_url=str(config.endpoint),
            timeout=httpx.Timeout(
                config.timeout_seconds, connect=config.connect_timeout_seconds
            ),
            transport=transport,
            trust_env=False,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _post[Response: BaseModel](
        self, path: str, payload: dict[str, object], schema: type[Response]
    ) -> Response:
        budget = _budget.get()
        remaining = check_deadline()
        generation = path == "api/generate"
        trace = budget[2] if budget else None
        outer = _run_budget.get()
        if generation:
            if trace is not None and trace.llm_calls >= budget[1]:
                raise OllamaError("Pipeline LLM call budget exhausted")
            if outer is not None:
                if outer.max_calls is not None and outer.calls >= outer.max_calls:
                    raise RunBudgetExceeded("Experiment inference budget exhausted")
                outer.calls += 1
        if trace is not None:
            if generation:
                trace.llm_calls += 1
            else:
                trace.embedding_calls += 1
        started = monotonic()
        result = None
        try:
            kwargs = {}
            if remaining is not None:
                kwargs["timeout"] = httpx.Timeout(
                    min(remaining, self.config.timeout_seconds),
                    connect=min(remaining, self.config.connect_timeout_seconds),
                )
            response = self._client.post(path, json=payload, **kwargs)
            response.raise_for_status()
            result = schema.model_validate_json(response.content)
            check_deadline()
            return result
        except httpx.TimeoutException as exc:
            raise OllamaError(f"Ollama request to {path} timed out") from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaError(
                f"Ollama returned HTTP {exc.response.status_code} for {path}"
            ) from exc
        except httpx.RequestError as exc:
            raise OllamaError(f"Ollama request to {path} failed: {exc}") from exc
        except ValidationError as exc:
            raise OllamaError(
                f"Ollama returned an invalid response for {path}"
            ) from exc
        finally:
            if trace is not None:
                prompt = getattr(result, "prompt_eval_count", None)
                output = getattr(result, "eval_count", None)
                trace.calls.append(
                    CallTrace(
                        stage="llm" if generation else "embedding",
                        latency_ms=(monotonic() - started) * 1000,
                        prompt_tokens=prompt,
                        output_tokens=output,
                    )
                )
                if generation:
                    trace.prompt_tokens += prompt or 0
                    trace.output_tokens += output or 0
                    trace.token_usage_complete &= (
                        prompt is not None and output is not None
                    )

    def generate(self, prompt: str) -> str:
        return self.generate_with_details(prompt).response

    def generate_with_details(
        self,
        prompt: str,
        *,
        system: str | None = None,
        options: dict[str, int | float] | None = None,
        think: bool | None = None,
        response_format: dict[str, object] | str | None = None,
    ) -> OllamaGeneration:
        family = self.config.generation_model.rsplit("/", 1)[-1].split(":", 1)[0]
        if family in {"llama3.1", "gemma3"}:
            if think:
                raise ValueError(
                    f"The {family} profile does not support the thinking option"
                )
            think = None
        payload: dict[str, object] = {
            "model": self.config.generation_model,
            "prompt": prompt,
            "stream": False,
        }
        for key, value in (
            ("system", system),
            ("options", options),
            ("think", think),
            ("format", response_format),
        ):
            if value is not None:
                payload[key] = value
        result = self._post("api/generate", payload, OllamaGeneration)
        if not result.done:
            raise OllamaError("Ollama returned an incomplete generation")
        return result

    def _inventory_timeout(self) -> httpx.Timeout:
        remaining = check_deadline()
        return httpx.Timeout(
            self.config.timeout_seconds
            if remaining is None
            else min(remaining, self.config.timeout_seconds),
            connect=self.config.connect_timeout_seconds
            if remaining is None
            else min(remaining, self.config.connect_timeout_seconds),
        )

    def installed_models(self) -> dict[str, dict]:
        try:
            response = self._client.get("api/tags", timeout=self._inventory_timeout())
            response.raise_for_status()
            check_deadline()
            return {row["name"]: row for row in response.json()["models"]}
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise OllamaError("Unable to read local Ollama model inventory") from exc

    def show_model(self, tag: str) -> dict:
        try:
            response = self._client.post(
                "api/show", json={"model": tag}, timeout=self._inventory_timeout()
            )
            response.raise_for_status()
            check_deadline()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaError(f"Unable to inspect local Ollama model {tag}") from exc

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        result = self._post(
            "api/embed",
            {
                "model": model or self.config.embedding_model,
                "input": texts,
                "truncate": False,
            },
            _EmbeddingResponse,
        )
        if len(result.embeddings) != len(texts):
            raise OllamaError("Ollama returned the wrong number of embeddings")
        if len({len(vector) for vector in result.embeddings}) != 1:
            raise OllamaError("Ollama returned embeddings with inconsistent dimensions")
        return result.embeddings
