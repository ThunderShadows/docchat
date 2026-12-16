from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/config.py -> parents[2] is the repo root, wherever Python is started from.
REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env also holds POSTGRES_* for docker compose
    )

    embedder: Literal["gemini", "fake"] = "gemini"  # ADR 0008
    gemini_api_key: str = ""  # required only when embedder == "gemini"
    database_url: str
    api_key: str = ""
    allowed_origin: str = "http://localhost:5173"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    chunk_size: int = 800  # characters; the eval also runs 500 (ADR 0007)
    chunk_overlap: int = 100  # use 50 together with chunk_size=500
    retrieval_k: int = Field(default=5, ge=1)  # chunks passed to the prompt (ADR 0013)
    retrieval_min_score: float | None = None  # drop weaker hits; None keeps all

    @model_validator(mode="after")
    def _require_key_for_gemini(self) -> Self:
        if self.embedder == "gemini" and not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when EMBEDDER=gemini")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
