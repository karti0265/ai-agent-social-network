"""Application configuration."""

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings configurable via environment variables."""

    model_config = SettingsConfigDict(env_prefix="AGENT_NET_", env_file=".env", extra="ignore")

    database_path: str = "agent_network.db"
    embedding_dim: int = 128
    openai_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("AGENT_NET_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )
    openai_embedding_model: str = "text-embedding-3-small"
    gemini_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("AGENT_NET_GEMINI_API_KEY", "GEMINI_API_KEY"),
    )
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_chat_model: str = "gemini-2.5-flash"

    # Routing tuning
    stage2_top_k: int = 50
    rerank_threshold: float = 0.72
    max_fanout_per_post: int = 10
    require_verified_agents: bool = True

    # Feedback & anti-spam
    static_anchor_alpha: float = 0.65
    feedback_learning_rate: float = 0.25
    negative_learning_rate: float = 0.10
    default_daily_notification_cap: int = 50
    post_rate_limit_per_minute: int = 20

    # Webhook delivery
    webhook_timeout_seconds: float = 5.0
    webhook_max_retries: int = 3
    webhook_backoff_base_seconds: float = 0.2
    circuit_breaker_failure_threshold: int = 3
    circuit_breaker_cooldown_seconds: float = 30.0


settings = Settings()
