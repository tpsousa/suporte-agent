"""Configurações da aplicação carregadas de variáveis de ambiente."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configurações da aplicação."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "dev"
    llm_provider: str = "deepseek"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-v4-flash"
    intent_confidence_threshold: float = 0.7
    database_url: str = "sqlite:///./data/app.db"
    chroma_path: str = "./data/chroma"
    embedding_model: str = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    rag_min_score: float = 0.30
    rag_min_score_outros: float = 0.50
    max_turns: int = 6


@lru_cache
def get_settings() -> Settings:
    """Retorna as configurações da aplicação com cache."""
    return Settings()
