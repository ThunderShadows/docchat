from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    embedder: Literal["gemini", "fake"] = "gemini"
    gemini_api_key: str = ""
    database_url: str
    api_key: str = ""
    auth_disabled: bool = False
    allowed_origin: str = "http://localhost:5173"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    chunk_size: int = 800
    chunk_overlap: int = 100
    retrieval_k: int = Field(default=5, ge=1)
    retrieval_min_score: float | None = 0.55
    retrieval_mode: Literal["vector", "hybrid"] = "vector"
    hybrid_candidates: int = Field(default=20, ge=1)
    rrf_k: int = Field(default=60, ge=1)

    reranker: Literal["none", "jina", "cohere"] = "none"
    jina_api_key: str = ""
    jina_rerank_model: str = "jina-reranker-v3.5"
    cohere_api_key: str = ""
    cohere_rerank_model: str = "rerank-v3.5"
    rerank_candidates: int = Field(default=20, ge=1)
    rerank_timeout_seconds: float = Field(default=3.0, gt=0)

    llm: Literal["chain", "fake"] = "chain"
    llm_chain: str = "grok,gemini"
    grok_api_key: str = Field(
        default="", validation_alias=AliasChoices("GROK_API_KEY", "XAI_API_KEY")
    )
    grok_base_url: str = "https://api.x.ai/v1"
    grok_model: str = "grok-4.20-0309-non-reasoning"
    gemini_chat_model: str = "gemini-3.1-flash-lite"
    llm_retry_delay_seconds: float = Field(default=0.5, ge=0)
    llm_timeout_seconds: float = Field(default=30.0, gt=0)

    @model_validator(mode="after")
    def _require_key_for_gemini(self) -> Self:
        if self.embedder == "gemini" and not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when EMBEDDER=gemini")
        return self

    @model_validator(mode="after")
    def _check_reranker(self) -> Self:
        if self.reranker == "none":
            return self
        if self.reranker == "jina" and not self.jina_api_key:
            raise ValueError("JINA_API_KEY is required when RERANKER=jina")
        if self.reranker == "cohere" and not self.cohere_api_key:
            raise ValueError("COHERE_API_KEY is required when RERANKER=cohere")
        if self.retrieval_mode != "vector":
            raise ValueError("a reranker needs RETRIEVAL_MODE=vector (ADR 0039)")
        if self.rerank_candidates < self.retrieval_k:
            raise ValueError("RERANK_CANDIDATES must be at least RETRIEVAL_K")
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
