"""Runtime configuration, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

API_KEY_URL = "https://build.nvidia.com/settings/api-keys"
MODELS_URL = "https://build.nvidia.com/models"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

# Both defaults answered real API calls on 2026-12-12. Hosted models get retired; run
# `stochasticgpt doctor --live` to check the configured ones against your key.
DEFAULT_CHAT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"
THINKING_MODES = ("off", "on", "default")

DEFAULT_DATA_DIR = Path("data/textbook")
DEFAULT_INDEX_DIR = Path("index")
DEFAULT_LOG_FILE = Path("logs/interactions.jsonl")
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


class ConfigError(ValueError):
    """Raised when configuration is missing or invalid. The message tells the user how to fix it."""


@dataclass(frozen=True)
class Settings:
    """Every tunable value in one place. Build it with :meth:`Settings.from_env`."""

    api_key: str | None = field(default=None, repr=False)  # never printed or logged
    chat_model: str = DEFAULT_CHAT_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    data_dir: Path = DEFAULT_DATA_DIR
    index_dir: Path = DEFAULT_INDEX_DIR
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4
    temperature: float = 0.2
    max_tokens: int = 2048
    # Reasoning ("thinking") for chat models whose template supports `enable_thinking`, such as
    # the Nemotron family: "off" answers straight away, "on" reasons first (slower, and the
    # reasoning tokens count against max_tokens), "default" sends nothing and lets the model
    # decide. Use "default" for models that reject the `chat_template_kwargs` parameter.
    thinking: str = "off"
    # Earlier question/answer pairs sent with a follow-up question, and used to rewrite it into a
    # standalone search query. 0 answers every question on its own (no extra model call).
    history_turns: int = 3
    # Local log of questions, retrieved excerpts, answers and feedback (see interactions.py).
    logging: bool = True
    log_file: Path = DEFAULT_LOG_FILE

    def __post_init__(self) -> None:
        if self.chunk_size < 100:
            raise ConfigError("STOCHASTICGPT_CHUNK_SIZE must be at least 100 characters.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ConfigError(
                "STOCHASTICGPT_CHUNK_OVERLAP must be >= 0 and smaller than "
                "STOCHASTICGPT_CHUNK_SIZE."
            )
        if not 1 <= self.top_k <= 20:
            raise ConfigError("STOCHASTICGPT_TOP_K must be between 1 and 20.")
        if not 0.0 <= self.temperature <= 1.0:
            raise ConfigError("STOCHASTICGPT_TEMPERATURE must be between 0.0 and 1.0.")
        if self.max_tokens < 1:
            raise ConfigError("STOCHASTICGPT_MAX_TOKENS must be a positive integer.")
        if not 0 <= self.history_turns <= 10:
            raise ConfigError("STOCHASTICGPT_HISTORY_TURNS must be between 0 and 10.")
        if self.thinking not in THINKING_MODES:
            raise ConfigError(
                f"STOCHASTICGPT_THINKING must be one of {', '.join(THINKING_MODES)}; "
                f"got {self.thinking!r}."
            )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Read settings from ``env`` (default ``os.environ``); unset variables keep defaults."""
        env = os.environ if env is None else env

        def text(name: str, default: str) -> str:
            value = env.get(name, "").strip()
            return value or default

        def number(name: str, default: int | float, kind: type) -> int | float:
            raw = env.get(name, "").strip()
            if not raw:
                return default
            try:
                return kind(raw)
            except ValueError:
                what = "an integer" if kind is int else "a number"
                raise ConfigError(f"{name} must be {what}, got {raw!r}.") from None

        def flag(name: str, default: bool) -> bool:
            raw = env.get(name, "").strip().lower()
            if not raw:
                return default
            if raw in _TRUE:
                return True
            if raw in _FALSE:
                return False
            raise ConfigError(f"{name} must be on or off, got {raw!r}.")

        api_key = env.get("NVIDIA_API_KEY", "").strip() or None
        return cls(
            api_key=api_key,
            chat_model=text("STOCHASTICGPT_CHAT_MODEL", DEFAULT_CHAT_MODEL),
            embedding_model=text("STOCHASTICGPT_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            data_dir=Path(text("STOCHASTICGPT_DATA_DIR", str(DEFAULT_DATA_DIR))),
            index_dir=Path(text("STOCHASTICGPT_INDEX_DIR", str(DEFAULT_INDEX_DIR))),
            chunk_size=number("STOCHASTICGPT_CHUNK_SIZE", cls.chunk_size, int),
            chunk_overlap=number("STOCHASTICGPT_CHUNK_OVERLAP", cls.chunk_overlap, int),
            top_k=number("STOCHASTICGPT_TOP_K", cls.top_k, int),
            temperature=number("STOCHASTICGPT_TEMPERATURE", cls.temperature, float),
            max_tokens=number("STOCHASTICGPT_MAX_TOKENS", cls.max_tokens, int),
            thinking=text("STOCHASTICGPT_THINKING", cls.thinking).lower(),
            history_turns=number("STOCHASTICGPT_HISTORY_TURNS", cls.history_turns, int),
            logging=flag("STOCHASTICGPT_LOGGING", cls.logging),
            log_file=Path(text("STOCHASTICGPT_LOG_FILE", str(DEFAULT_LOG_FILE))),
        )

    def require_api_key(self) -> str:
        """Return the API key, or raise a :class:`ConfigError` explaining where to get one."""
        if not self.api_key:
            raise ConfigError(
                f"NVIDIA_API_KEY is not set. Sign in at {API_KEY_URL} (free NVIDIA account), "
                "create an API key, then put NVIDIA_API_KEY=nvapi-... in a .env file in the "
                "project root."
            )
        return self.api_key
