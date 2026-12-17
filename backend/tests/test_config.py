import pytest
from pydantic import ValidationError

from app.config import Settings


def make_settings(**overrides: object) -> Settings:
    # _env_file=None: ignore the repo-root .env so the test is self-contained
    return Settings(_env_file=None, database_url="postgresql://x", **overrides)


def test_gemini_embedder_requires_an_api_key() -> None:
    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        make_settings(embedder="gemini", gemini_api_key="")


def test_fake_embedder_needs_no_api_key() -> None:
    assert make_settings(embedder="fake").gemini_api_key == ""


def test_embedder_defaults_to_gemini_and_rejects_unknown_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # conftest.py forces EMBEDDER=fake; remove it to see the real default
    monkeypatch.delenv("EMBEDDER")
    assert make_settings(gemini_api_key="k").embedder == "gemini"
    with pytest.raises(ValidationError):
        make_settings(embedder="other")


def test_retrieval_settings_default_and_can_be_overridden() -> None:
    default = make_settings(embedder="fake")
    assert default.retrieval_k == 5
    assert default.retrieval_min_score == 0.55  # measured, ADR 0017

    tuned = make_settings(embedder="fake", retrieval_k=8, retrieval_min_score=0.4)
    assert tuned.retrieval_k == 8
    assert tuned.retrieval_min_score == 0.4
    off = make_settings(embedder="fake", retrieval_min_score=None)
    assert off.retrieval_min_score is None  # None keeps every hit


def test_retrieval_k_must_be_at_least_one() -> None:
    with pytest.raises(ValidationError):
        make_settings(embedder="fake", retrieval_k=0)


def test_llm_defaults_to_the_chain_and_needs_a_provider_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # conftest.py forces LLM=fake; remove it to see the real default
    monkeypatch.delenv("LLM")
    with pytest.raises(ValidationError, match="LLM=chain"):
        make_settings(embedder="fake")

    settings = make_settings(embedder="fake", gemini_api_key="k")
    assert settings.llm == "chain"
    assert settings.llm_provider_names == ["grok", "gemini"]
    assert settings.llm_retry_delay_seconds == 0.5


def test_either_provider_key_is_enough_for_the_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM")

    assert make_settings(embedder="fake", grok_api_key="g").llm == "chain"


def test_chain_rejects_unknown_provider_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM")
    with pytest.raises(ValidationError, match="Unknown provider"):
        make_settings(embedder="fake", gemini_api_key="k", llm_chain="grok,openai")


@pytest.mark.parametrize("name", ["GROK_API_KEY", "XAI_API_KEY"])
def test_grok_key_is_read_from_either_env_name(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.delenv("GROK_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.setenv(name, "from-env")

    assert make_settings(embedder="fake", llm="fake").grok_api_key == "from-env"


def test_fake_llm_needs_no_keys() -> None:
    assert make_settings(embedder="fake", llm="fake").llm == "fake"
