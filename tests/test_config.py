from pathlib import Path

import pytest

from stochasticgpt.config import (
    API_KEY_URL,
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    ConfigError,
    Settings,
)


def test_defaults_when_environment_is_empty():
    s = Settings.from_env({})
    assert s.api_key is None
    assert s.chat_model == DEFAULT_CHAT_MODEL
    assert s.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert s.data_dir == Path("data/textbook")
    assert s.index_dir == Path("index")
    assert (s.chunk_size, s.chunk_overlap, s.top_k) == (1000, 150, 4)
    assert (s.max_tokens, s.thinking) == (2048, "off")


def test_environment_overrides():
    s = Settings.from_env(
        {
            "NVIDIA_API_KEY": "  nvapi-abc  ",
            "STOCHASTICGPT_CHAT_MODEL": "some/chat",
            "STOCHASTICGPT_EMBEDDING_MODEL": "some/embed",
            "STOCHASTICGPT_DATA_DIR": "pdfs",
            "STOCHASTICGPT_INDEX_DIR": "out",
            "STOCHASTICGPT_CHUNK_SIZE": "500",
            "STOCHASTICGPT_CHUNK_OVERLAP": "0",
            "STOCHASTICGPT_TOP_K": "6",
            "STOCHASTICGPT_TEMPERATURE": "0.7",
            "STOCHASTICGPT_MAX_TOKENS": "256",
            "STOCHASTICGPT_THINKING": "On",
        }
    )
    assert s.api_key == "nvapi-abc"
    assert (s.chat_model, s.embedding_model) == ("some/chat", "some/embed")
    assert (s.data_dir, s.index_dir) == (Path("pdfs"), Path("out"))
    assert (s.chunk_size, s.chunk_overlap, s.top_k) == (500, 0, 6)
    assert (s.temperature, s.max_tokens, s.thinking) == (0.7, 256, "on")


def test_blank_values_fall_back_to_defaults():
    s = Settings.from_env({"NVIDIA_API_KEY": "", "STOCHASTICGPT_TOP_K": "  "})
    assert s.api_key is None
    assert s.top_k == 4


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"STOCHASTICGPT_TOP_K": "four"}, "STOCHASTICGPT_TOP_K must be an integer"),
        ({"STOCHASTICGPT_TEMPERATURE": "hot"}, "STOCHASTICGPT_TEMPERATURE must be a number"),
        ({"STOCHASTICGPT_CHUNK_OVERLAP": "1000"}, "CHUNK_OVERLAP"),
        ({"STOCHASTICGPT_CHUNK_SIZE": "50"}, "CHUNK_SIZE"),
        ({"STOCHASTICGPT_TOP_K": "0"}, "TOP_K"),
        ({"STOCHASTICGPT_TEMPERATURE": "1.5"}, "TEMPERATURE"),
        ({"STOCHASTICGPT_MAX_TOKENS": "0"}, "MAX_TOKENS"),
        ({"STOCHASTICGPT_THINKING": "maybe"}, "STOCHASTICGPT_THINKING must be one of"),
    ],
)
def test_invalid_values_raise_config_error(env, message):
    with pytest.raises(ConfigError, match=message):
        Settings.from_env(env)


def test_missing_key_error_says_where_to_get_one():
    with pytest.raises(ConfigError) as err:
        Settings().require_api_key()
    assert API_KEY_URL in str(err.value)
    assert "NVIDIA_API_KEY" in str(err.value)


def test_repr_never_shows_the_key():
    assert "nvapi-secret" not in repr(Settings(api_key="nvapi-secret"))
