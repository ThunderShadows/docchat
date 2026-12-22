"""LLM tests. Offline: mock HTTP transport, stub Gemini client, fake sleep."""

import json
import socket
import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace

import httpx
import httpx2
import pytest
from google.genai.errors import ClientError

from app.config import Settings, get_settings
from app.llm import (
    INTERRUPTED_MESSAGE,
    RATE_LIMITED_MESSAGE,
    UNAVAILABLE_MESSAGE,
    FakeLlm,
    FallbackLlm,
    GeminiLlm,
    LlmUnavailableError,
    OpenAICompatLlm,
    ProviderError,
    get_llm,
)

API_KEY = "sk-secret-do-not-leak"


def test_guard_pytest_uses_the_fake_llm() -> None:
    assert isinstance(get_llm(get_settings()), FakeLlm)


# --- FakeLlm ---------------------------------------------------------------


def test_fake_streams_the_reply_in_pieces_and_records_the_prompt() -> None:
    llm = FakeLlm("Hi there, nice to meet you")

    pieces = list(llm.stream("be brief", "Say hi in 5 words"))

    assert len(pieces) == 6
    assert "".join(pieces) == "Hi there, nice to meet you"
    assert llm.calls == [("be brief", "Say hi in 5 words")]


# --- OpenAI-compatible provider (Grok) --------------------------------------


def sse(*pieces: str) -> bytes:
    events = [{"choices": [{"delta": {"role": "assistant"}}]}]  # role only, no text
    events += [{"choices": [{"delta": {"content": p}}]} for p in pieces]
    events.append({"choices": []})  # e.g. a final usage chunk
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    return (body + "data: [DONE]\n\n").encode()


def grok(handler) -> OpenAICompatLlm:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatLlm(
        "grok", "https://api.x.ai/v1/", API_KEY, "grok-test", client=client
    )


def test_openai_compat_streams_text_and_sends_the_expected_request() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=sse("Hello", " there"))

    text = "".join(grok(handler).stream("sys prompt", "user prompt"))

    assert text == "Hello there"
    request = seen[0]
    assert str(request.url) == "https://api.x.ai/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {API_KEY}"
    assert json.loads(request.content) == {
        "model": "grok-test",
        "stream": True,
        "messages": [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": "user prompt"},
        ],
    }


@pytest.mark.parametrize(
    "status, retryable",
    [(429, True), (500, True), (503, True), (401, False), (400, False)],
)
def test_openai_compat_http_errors_become_provider_errors(
    status: int, retryable: bool
) -> None:
    llm = grok(lambda request: httpx.Response(status, json={"error": "nope"}))

    with pytest.raises(ProviderError) as caught:
        list(llm.stream("s", "u"))

    assert caught.value.status == status
    assert caught.value.retryable is retryable
    assert API_KEY not in str(caught.value)


def test_openai_compat_network_errors_are_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(ProviderError) as caught:
        list(grok(handler).stream("s", "u"))

    assert caught.value.retryable is True
    assert caught.value.status is None


# --- Gemini provider --------------------------------------------------------


class StubModels:
    def __init__(self, chunks=(), error: Exception | None = None) -> None:
        self.chunks = chunks
        self.error = error
        self.kwargs: dict = {}

    def generate_content_stream(self, **kwargs):
        self.kwargs = kwargs

        def run():
            yield from self.chunks
            if self.error:
                raise self.error

        return run()


def gemini(models: StubModels) -> GeminiLlm:
    return GeminiLlm("unused", "gemini-test", client=SimpleNamespace(models=models))


def test_gemini_streams_text_and_passes_model_and_system_prompt() -> None:
    models = StubModels(
        [
            SimpleNamespace(text="Hi "),
            SimpleNamespace(text=None),
            SimpleNamespace(text="there"),
        ]
    )

    text = "".join(gemini(models).stream("sys prompt", "user prompt"))

    assert text == "Hi there"  # chunks without text are skipped
    assert models.kwargs["model"] == "gemini-test"
    assert models.kwargs["contents"] == "user prompt"
    assert models.kwargs["config"].system_instruction == "sys prompt"


@pytest.mark.parametrize("code, retryable", [(429, True), (500, True), (403, False)])
def test_gemini_api_errors_become_provider_errors(code: int, retryable: bool) -> None:
    error = ClientError(code, {"error": {"message": "x", "status": "STATUS"}})

    with pytest.raises(ProviderError) as caught:
        list(gemini(StubModels(error=error)).stream("s", "u"))

    assert caught.value.status == code
    assert caught.value.retryable is retryable


# --- FallbackLlm: retry, backoff, fall through -------------------------------


def err(status: int) -> ProviderError:
    return ProviderError(
        "p", f"HTTP {status}", status=status, retryable=status == 429 or status >= 500
    )


class Scripted:
    """A provider whose k-th call does steps[k]: pieces, an error, or (pieces, error)."""

    def __init__(self, *steps) -> None:
        self.steps = list(steps)
        self.calls = 0

    def stream(self, system: str, user: str):
        self.calls += 1
        return self._run(self.steps.pop(0))

    @staticmethod
    def _run(step):
        if isinstance(step, ProviderError):
            raise step
        pieces, error = step if isinstance(step, tuple) else (step, None)
        yield from pieces
        if error:
            raise error


def chain(*providers: Scripted, **kwargs) -> tuple[FallbackLlm, list[float]]:
    sleeps: list[float] = []
    named = [(f"p{i}", p) for i, p in enumerate(providers)]
    return FallbackLlm(named, sleep=sleeps.append, **kwargs), sleeps


def test_first_provider_answers_and_the_rest_are_untouched() -> None:
    primary, backup = Scripted(["Hel", "lo"]), Scripted(["unused"])
    llm, sleeps = chain(primary, backup)

    assert list(llm.stream("s", "u")) == ["Hel", "lo"]
    assert backup.calls == 0
    assert sleeps == []


def test_retries_once_after_a_retryable_error_then_succeeds() -> None:
    primary, backup = Scripted(err(429), ["ok"]), Scripted(["unused"])
    llm, sleeps = chain(primary, backup)

    assert "".join(llm.stream("s", "u")) == "ok"
    assert primary.calls == 2
    assert sleeps == [0.5]
    assert backup.calls == 0


def test_falls_through_to_the_next_provider_after_the_retry_fails() -> None:
    primary, backup = Scripted(err(500), err(500)), Scripted(["from backup"])
    llm, sleeps = chain(primary, backup)

    assert "".join(llm.stream("s", "u")) == "from backup"
    assert primary.calls == 2
    assert sleeps == [0.5]


def test_non_retryable_errors_skip_the_retry_but_still_fall_through() -> None:
    primary, backup = Scripted(err(401)), Scripted(["from backup"])
    llm, sleeps = chain(primary, backup)

    assert "".join(llm.stream("s", "u")) == "from backup"
    assert primary.calls == 1
    assert sleeps == []


def test_backoff_doubles_with_each_retry() -> None:
    only = Scripted(err(503), err(503), err(503), err(503))
    llm, sleeps = chain(only, retries=3, retry_delay=0.5)

    with pytest.raises(LlmUnavailableError):
        list(llm.stream("s", "u"))

    assert sleeps == [0.5, 1.0, 2.0]


def test_all_providers_rate_limited_gives_the_rate_limit_message() -> None:
    llm, sleeps = chain(Scripted(err(429), err(429)), Scripted(err(429), err(429)))

    with pytest.raises(LlmUnavailableError) as caught:
        list(llm.stream("s", "u"))

    assert caught.value.rate_limited is True
    assert str(caught.value) == RATE_LIMITED_MESSAGE
    assert sleeps == [0.5, 0.5]


def test_other_failures_give_the_unavailable_message() -> None:
    llm, _ = chain(Scripted(err(429), err(429)), Scripted(err(500), err(500)))

    with pytest.raises(LlmUnavailableError) as caught:
        list(llm.stream("s", "u"))

    assert caught.value.rate_limited is False
    assert str(caught.value) == UNAVAILABLE_MESSAGE


def test_a_break_after_the_first_token_is_reported_and_not_retried() -> None:
    primary, backup = Scripted((["Hel"], err(500))), Scripted(["unused"])
    llm, sleeps = chain(primary, backup)
    received: list[str] = []

    with pytest.raises(LlmUnavailableError) as caught:
        received.extend(llm.stream("s", "u"))  # keeps pieces seen before the error

    assert received == ["Hel"]
    assert str(caught.value) == INTERRUPTED_MESSAGE
    assert primary.calls == 1 and backup.calls == 0
    assert sleeps == []


def test_an_empty_reply_is_not_an_error() -> None:
    llm, _ = chain(Scripted([]), Scripted(["unused"]))

    assert list(llm.stream("s", "u")) == []


def test_a_chain_needs_at_least_one_provider() -> None:
    with pytest.raises(ValueError):
        FallbackLlm([])


# --- get_llm -----------------------------------------------------------------


def make_settings(**overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql://x",
        embedder="fake",
        llm="chain",
        **overrides,
    )


def test_get_llm_builds_the_chain_in_order() -> None:
    llm = get_llm(make_settings(grok_api_key="g", gemini_api_key="k"))

    assert isinstance(llm, FallbackLlm)
    assert llm.provider_names == ["grok", "gemini"]


def test_get_llm_skips_providers_without_a_key() -> None:
    llm = get_llm(make_settings(gemini_api_key="k"))

    assert llm.provider_names == ["gemini"]


def test_get_llm_follows_the_configured_order() -> None:
    llm = get_llm(
        make_settings(grok_api_key="g", gemini_api_key="k", llm_chain="gemini,grok")
    )

    assert llm.provider_names == ["gemini", "grok"]


def test_get_llm_returns_the_fake_when_asked() -> None:
    settings = Settings(
        _env_file=None, database_url="postgresql://x", embedder="fake", llm="fake"
    )

    assert isinstance(get_llm(settings), FakeLlm)


# --- Gemini chat timeout (ADR 0030) --------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        httpx2.ReadTimeout("slow"),  # what google-genai really raises
        httpx2.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
    ],
    ids=["httpx2-timeout", "httpx2-connect", "httpx-timeout"],
)
def test_gemini_network_errors_from_either_httpx_are_retryable_provider_errors(
    error: Exception,
) -> None:
    with pytest.raises(ProviderError) as caught:
        list(gemini(StubModels(error=error)).stream("s", "u"))

    assert caught.value.retryable is True
    assert caught.value.status is None


@pytest.fixture
def silent_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A local server that accepts connections and never answers (a stuck model).

    The Gemini SDK reads its base URL from this variable, so no real request is made.
    """
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(5)
    held: list[socket.socket] = []

    def accept() -> None:
        while True:
            try:
                connection, _ = server.accept()
            except OSError:
                return
            held.append(connection)

    threading.Thread(target=accept, daemon=True).start()
    monkeypatch.setenv(
        "GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{server.getsockname()[1]}"
    )
    yield
    server.close()
    for connection in held:
        connection.close()


def test_the_real_gemini_client_gives_up_on_a_silent_server(
    silent_server: None,
) -> None:
    llm = GeminiLlm("fake-key", "gemini-test", timeout_seconds=0.3)
    started = time.perf_counter()

    with pytest.raises(ProviderError) as caught:
        list(llm.stream("s", "u"))

    assert time.perf_counter() - started < 5
    assert caught.value.retryable is True
    assert caught.value.status is None
    assert caught.value.provider == "gemini"


def test_the_timeout_setting_reaches_the_client_and_the_chain_fails_fast(
    silent_server: None,
) -> None:
    settings = Settings(
        _env_file=None,
        database_url="postgresql://unused",
        gemini_api_key="fake-key",
        llm="chain",
        llm_chain="gemini",
        llm_timeout_seconds=0.3,
        llm_retry_delay_seconds=0,
    )
    started = time.perf_counter()

    with pytest.raises(LlmUnavailableError) as caught:
        list(get_llm(settings).stream("s", "u"))

    assert time.perf_counter() - started < 5  # two timed-out tries, then the message
    assert str(caught.value) == UNAVAILABLE_MESSAGE
    assert caught.value.rate_limited is False


def test_the_timeout_defaults_to_30_seconds_and_must_be_positive() -> None:
    base = {
        "_env_file": None,
        "database_url": "postgresql://unused",
        "gemini_api_key": "k",
    }
    assert Settings(**base).llm_timeout_seconds == 30.0
    with pytest.raises(ValueError):
        Settings(**base, llm_timeout_seconds=0)
