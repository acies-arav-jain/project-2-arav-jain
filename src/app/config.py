
from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # General application settings
    app_env: str = "development"
    log_level: str = "INFO"
    api_key: SecretStr

    # LLM settings
    llm_api_key: SecretStr | None = None
    llm_model: str = ""
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2
    llm_cache_dir: str = ".cache/llm"


@lru_cache
def get_settings() -> Settings:
    return Settings()
