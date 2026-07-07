from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Model
    model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    adapter_path: str = ""  # empty -> serve the base model
    load_in_4bit: bool = True
    hf_token: str = ""

    # Generation defaults
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9

    # Serving
    system_prompt: str = (
        "You are a knowledgeable and empathetic medical assistant. "
        "Answer the patient's question clearly and accurately, and recommend "
        "consulting a healthcare professional when appropriate."
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
