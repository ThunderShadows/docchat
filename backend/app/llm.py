"""Chat models behind one interface, with retry and fallback (ADR 0014).

`Llm.stream(system, user)` yields the answer in pieces. Providers translate
their own errors into `ProviderError`; `FallbackLlm` retries and falls through
to the next provider, and raises `LlmUnavailableError` (with a message that is
safe to show a user) when nothing works.
"""

import json
import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import httpx2
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app.config import Settings

logger = logging.getLogger(__name__)

RATE_LIMITED_MESSAGE = (
    "The AI service is rate-limited right now. Please try again in a minute."
)
UNAVAILABLE_MESSAGE = (
    "The AI service is unavailable right now. Please try again in a moment."
)
INTERRUPTED_MESSAGE = "The answer was interrupted. Please try again."


class Llm(Protocol):
    def stream(self, system: str, user: str) -> Iterator[str]: ...


class ProviderError(Exception):
    """One provider call failed. Never contains a key or the prompt."""

    def __init__(
        self,
        provider: str,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.status = status
        self.retryable = retryable


class LlmUnavailableError(Exception):
    """Every provider failed. `str(error)` is a friendly message for the user."""

    def __init__(self, message: str, *, rate_limited: bool = False) -> None:
        super().__init__(message)
        self.rate_limited = rate_limited


def _is_retryable(status: int | None) -> bool:
    return status is not None and (status == 429 or status >= 500)


@dataclass
class CallTrace:
    """What one chat call did: who answered and how many provider attempts it took.

    A call that was not traced (a fake model) leaves `attempts` at 0 and `provider` empty.
    """

    provider: str | None = None
    attempts: int = 0
    fell_back: bool = False


def stream_traced(llm: Llm, system: str, user: str) -> tuple[Iterator[str], CallTrace]:
    """Start a chat call and return its pieces with a trace the call fills in as it runs."""
    traced = getattr(llm, "stream_traced", None)
    if traced is not None:
        return traced(system, user)
    return iter(llm.stream(system, user)), CallTrace()


class FakeLlm:
    """Offline stand-in for tests: streams a fixed reply word by word."""

    def __init__(self, reply: str = "Hi there, nice to meet you.") -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def stream(self, system: str, user: str) -> Iterator[str]:
        self.calls.append((system, user))
        words = self.reply.split(" ")
        for i, word in enumerate(words):
            yield word if i == len(words) - 1 else word + " "


class OpenAICompatLlm:
    """Any server speaking the OpenAI chat-completions API (xAI Grok, Groq, Ollama)."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = name
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._api_key = api_key
        self._model = model
        self._client = client or httpx.Client(timeout=httpx.Timeout(30.0, read=60.0))

    def stream(self, system: str, user: str) -> Iterator[str]:
        payload = {
            "model": self._model,
            "stream": True,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            with self._client.stream(
                "POST", self._url, json=payload, headers=headers
            ) as response:
                if response.status_code >= 400:
                    raise ProviderError(
                        self.name,
                        f"HTTP {response.status_code}",
                        status=response.status_code,
                        retryable=_is_retryable(response.status_code),
                    )
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        return
                    choices = json.loads(data).get("choices") or []
                    if not choices:
                        continue
                    piece = (choices[0].get("delta") or {}).get("content")
                    if piece:
                        yield piece
        except httpx.TransportError as exc:
            raise ProviderError(self.name, type(exc).__name__, retryable=True) from exc


class GeminiLlm:
    """Gemini through the google-genai client, streaming."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        client: Any = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._model = model
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(timeout=int(timeout_seconds * 1000)),
        )

    def stream(self, system: str, user: str) -> Iterator[str]:
        try:
            chunks = self._client.models.generate_content_stream(
                model=self._model,
                contents=user,
                config=genai_types.GenerateContentConfig(system_instruction=system),
            )
            for chunk in chunks:
                if chunk.text:
                    yield chunk.text
        except genai_errors.APIError as exc:
            raise ProviderError(
                self.name,
                f"HTTP {exc.code}",
                status=exc.code,
                retryable=_is_retryable(exc.code),
            ) from exc
        except (httpx.TransportError, httpx2.TransportError) as exc:
            raise ProviderError(self.name, type(exc).__name__, retryable=True) from exc


class FallbackLlm:
    """Try providers in order: retry a failing one, then move to the next.

    Retry and fallback only happen before the first token. Once text has been
    yielded, another provider cannot continue the same answer, so a break
    mid-stream becomes an "interrupted" error.
    """

    def __init__(
        self,
        providers: list[tuple[str, Llm]],
        retries: int = 1,
        retry_delay: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not providers:
            raise ValueError("FallbackLlm needs at least one provider")
        self._providers = providers
        self._retries = retries
        self._retry_delay = retry_delay
        self._sleep = sleep

    @property
    def provider_names(self) -> list[str]:
        return [name for name, _ in self._providers]

    def stream(self, system: str, user: str) -> Iterator[str]:
        return self._stream(system, user, CallTrace())

    def stream_traced(self, system: str, user: str) -> tuple[Iterator[str], CallTrace]:
        """Like `stream`, plus a trace of the provider and the attempts (ADR 0040)."""
        trace = CallTrace()
        return self._stream(system, user, trace), trace

    def _stream(self, system: str, user: str, trace: CallTrace) -> Iterator[str]:
        statuses: list[int | None] = []
        for index, (name, llm) in enumerate(self._providers):
            for attempt in range(self._retries + 1):
                trace.attempts += 1
                try:
                    pieces = iter(llm.stream(system, user))
                    first = next(pieces, None)
                except ProviderError as exc:
                    statuses.append(exc.status)
                    logger.warning(
                        "LLM provider %s failed (attempt %d): %s",
                        name,
                        attempt + 1,
                        exc,
                    )
                    if exc.retryable and attempt < self._retries:
                        self._sleep(self._retry_delay * 2**attempt)
                        continue
                    break
                trace.provider = name
                trace.fell_back = index > 0
                if first is None:
                    return
                yield first
                try:
                    yield from pieces
                except ProviderError as exc:
                    logger.warning("LLM provider %s broke mid-stream: %s", name, exc)
                    raise LlmUnavailableError(INTERRUPTED_MESSAGE) from exc
                return
        rate_limited = bool(statuses) and all(s == 429 for s in statuses)
        raise LlmUnavailableError(
            RATE_LIMITED_MESSAGE if rate_limited else UNAVAILABLE_MESSAGE,
            rate_limited=rate_limited,
        )


def get_llm(settings: Settings) -> Llm:
    """One setting (`LLM=fake`) swaps the real chain for the fake, as for embeddings."""
    if settings.llm == "fake":
        return FakeLlm()
    providers: list[tuple[str, Llm]] = []
    for name in settings.llm_provider_names:
        if name == "grok" and settings.grok_api_key:
            providers.append(
                (
                    name,
                    OpenAICompatLlm(
                        name,
                        settings.grok_base_url,
                        settings.grok_api_key,
                        settings.grok_model,
                    ),
                )
            )
        elif name == "gemini" and settings.gemini_api_key:
            providers.append(
                (
                    name,
                    GeminiLlm(
                        settings.gemini_api_key,
                        settings.gemini_chat_model,
                        timeout_seconds=settings.llm_timeout_seconds,
                    ),
                )
            )
    return FallbackLlm(providers, retry_delay=settings.llm_retry_delay_seconds)
