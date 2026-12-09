"""Configurações da aplicação carregadas de variáveis de ambiente."""

import logging
from functools import lru_cache
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

DEV_TICKET_SALT = "dev-ticket-salt"
PRODUCTION_ENVS = {"prod", "production"}


def sqlite_path(database_url: str) -> Path:
    """Converte uma URL SQLite em caminho de arquivo."""
    for prefix in ("sqlite:///", "sqlite://"):
        if database_url.startswith(prefix):
            return Path(database_url[len(prefix) :])
    return Path(database_url)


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
    ticket_salt: str = ""
    session_ttl_minutes: int = 120

    @model_validator(mode="after")
    def _default_dev_ticket_salt(self) -> "Settings":
        if self.ticket_salt.strip():
            return self
        if self.app_env.strip().lower() in PRODUCTION_ENVS:
            raise ValueError(
                "TICKET_SALT é obrigatório no ambiente de produção."
            )
        logger.warning(
            "ticket_salt_missing using_dev_default app_env=%s",
            self.app_env,
        )
        self.ticket_salt = DEV_TICKET_SALT
        return self


@lru_cache
def get_settings() -> Settings:
    """Retorna as configurações da aplicação com cache."""
    return Settings()
