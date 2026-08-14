"""Central configuration, loaded from environment / .env.

All tunables live here so there are no scattered magic numbers.
"""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Pinecone (real hosted vector DB + integrated inference embeddings) ---
    pinecone_api_key: str = ""
    pinecone_index_name: str = "legixo-legal-qa"
    pinecone_namespace: str = "default"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    # Pinecone-hosted embedding model (server-side embedding, no separate key).
    pinecone_embed_model: str = "llama-text-embed-v2"

    # --- LLM (OpenAI-compatible endpoint; defaults to Groq free tier) ---
    llm_api_key: str = ""
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "llama-3.3-70b-versatile"

    # --- Retrieval / graph tuning ---
    top_k: int = 5
    # Calibrated against real llama-text-embed-v2 cosine scores on this corpus:
    # relevant fact chunks land ~0.28-0.55, unsupported queries top out ~0.38 but
    # are then refused by the LLM grounding step. The gate is a cheap pre-filter;
    # the LLM is the final grounding arbiter. See docs/QA_STATUS.md.
    score_threshold: float = 0.25
    min_results: int = 1
    max_iterations: int = 2

    # --- Corpus ---
    corpus_dir: str = "data/corpus"

    def require_pinecone(self) -> None:
        if not self.pinecone_api_key:
            raise RuntimeError(
                "PINECONE_API_KEY is not set. Copy .env.example to .env and fill it in."
            )

    def require_llm(self) -> None:
        if not self.llm_api_key:
            raise RuntimeError(
                "LLM_API_KEY is not set. Copy .env.example to .env and fill it in."
            )


@lru_cache
def get_settings() -> Settings:
    return Settings()
