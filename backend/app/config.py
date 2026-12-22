from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/config.py -> parents[2] is the repo root, wherever Python is started from.
REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env also holds POSTGRES_* for docker compose
        populate_by_name=True,  # tests can pass grok_api_key=... despite the alias
    )

    embedder: Literal["gemini", "fake"] = "gemini"  # ADR 0008
    gemini_api_key: str = ""  # required only when embedder == "gemini"
    database_url: str
    api_key: str = ""  # required in X-API-Key on /api/* (ADR 0016); empty rejects all
    # Local development ONLY: skips the key check. Never set this in production.
    auth_disabled: bool = False
    allowed_origin: str = "http://localhost:5173"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    chunk_size: int = 800  # characters; the eval also runs 500 (ADR 0007)
    chunk_overlap: int = 100  # use 50 together with chunk_size=500
    retrieval_k: int = Field(default=5, ge=1)  # chunks passed to the prompt (ADR 0013)
    # Hits scoring below this are dropped; none left means "I don't know" and no
    # model call. 0.55 was measured with Gemini embeddings (ADR 0017). None keeps all.
    retrieval_min_score: float | None = 0.55

    # Chat providers (ADR 0014). Embeddings above stay on Gemini.
    llm: Literal["chain", "fake"] = "chain"
    # Tried in this order; providers without a key are skipped.
    llm_chain: str = "grok,gemini"
    # xAI key (paid API); empty skips Grok. xAI's docs call it XAI_API_KEY, so both work.
    grok_api_key: str = Field(
        default="", validation_alias=AliasChoices("GROK_API_KEY", "XAI_API_KEY")
    )
    grok_base_url: str = "https://api.x.ai/v1"
    grok_model: str = "grok-4.20-0309-non-reasoning"  # verify in the xAI console
    gemini_chat_model: str = "gemini-3.1-flash-lite"  # verify with the models list
    llm_retry_delay_seconds: float = Field(default=0.5, ge=0)
    # How long the Gemini chat call waits for the server before the attempt counts as failed
    # (then it is retried once, like a 503). Without it a slow model can hold a request for
    # minutes (ADR 0030).
    llm_timeout_seconds: float = Field(default=30.0, gt=0)

    @model_validator(mode="after")
    def _require_key_for_gemini(self) -> Self:
        if self.embedder == "gemini" and not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when EMBEDDER=gemini")
        return self

    @property
    def llm_provider_names(self) -> list[str]:
        return [n.strip().lower() for n in self.llm_chain.split(",") if n.strip()]

    @model_validator(mode="after")
    def _check_llm_chain(self) -> Self:
        if self.llm == "fake":
            return self
        keys = {"grok": self.grok_api_key, "gemini": self.gemini_api_key}
        unknown = [n for n in self.llm_provider_names if n not in keys]
        if unknown:
            raise ValueError(f"Unknown provider in LLM_CHAIN: {', '.join(unknown)}")
        if not any(keys[n] for n in self.llm_provider_names):
            raise ValueError(
                "LLM=chain needs an API key for at least one provider in LLM_CHAIN "
                "(GROK_API_KEY or GEMINI_API_KEY)"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
