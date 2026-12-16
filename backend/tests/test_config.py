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
    assert default.retrieval_min_score is None

    tuned = make_settings(embedder="fake", retrieval_k=8, retrieval_min_score=0.4)
    assert tuned.retrieval_k == 8
    assert tuned.retrieval_min_score == 0.4


def test_retrieval_k_must_be_at_least_one() -> None:
    with pytest.raises(ValidationError):
        make_settings(embedder="fake", retrieval_k=0)
