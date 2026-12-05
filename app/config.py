"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Meta WhatsApp Cloud API
    whatsapp_verify_token: str = "splitbot_verify_token_change_me"
    whatsapp_access_token: str = ""
    whatsapp_phone_number_id: str = ""
    whatsapp_app_secret: str = ""
    whatsapp_api_version: str = "v20.0"

    # Storage & runtime
    database_url: str = ""
    database_path: str = "data/splitbot.db"
    simulator_mode: bool = True
    default_currency: str = "INR"

    # Freemium tier limits
    free_max_groups: int = 3
    free_max_monthly_txns: int = 50


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
