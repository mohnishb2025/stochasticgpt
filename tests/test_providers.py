import io
import json

import pytest

from stochasticgpt import providers
from stochasticgpt.config import API_KEY_URL, ConfigError, Settings

SETTINGS = Settings(api_key="nvapi-test", chat_model="c/m", embedding_model="e/m")


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("[403] Forbidden\nAuthorization failed", "rejected the API key"),
        ("[401] Unauthorized", "rejected the API key"),
        ("[404] Not Found", "could not find one of the configured models"),
        ("[429] Too Many Requests", "rate-limited"),
        ("[503] Service Unavailable", "server error"),
        ("connection reset", "Request to NVIDIA failed: connection reset"),
    ],
)
def test_explain_api_error(message, expected):
    assert expected in providers.explain_api_error(Exception(message), SETTINGS)


def test_key_errors_point_to_the_key_page():
    assert API_KEY_URL in providers.explain_api_error(Exception("[403] Forbidden"), SETTINGS)


def test_model_errors_name_the_configured_models():
    text = providers.explain_api_error(Exception("[404] Not Found"), SETTINGS)
    assert "'c/m'" in text and "'e/m'" in text


def test_is_api_error_separates_api_failures_from_bugs():
    assert providers.is_api_error(Exception("[403] Forbidden"))
    assert providers.is_api_error(ConnectionError("refused"))
    assert providers.is_api_error(TimeoutError())
    assert not providers.is_api_error(TypeError("bug"))
    assert not providers.is_api_error(KeyError("bug"))


def test_list_catalog_models_parses_the_models_endpoint(monkeypatch):
    payload = {"data": [{"id": "a/chat"}, {"id": "b/embed"}]}
    seen = {}

    def fake_urlopen(url, timeout):
        seen["url"] = url
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(providers.urllib.request, "urlopen", fake_urlopen)
    assert providers.list_catalog_models() == {"a/chat", "b/embed"}
    assert seen["url"] == "https://integrate.api.nvidia.com/v1/models"


class Recorder:
    """Stands in for an NVIDIA client class and keeps the arguments it was built with."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs


@pytest.fixture
def recorded_clients(monkeypatch):
    import langchain_nvidia_ai_endpoints as nvidia

    monkeypatch.setattr(nvidia, "ChatNVIDIA", Recorder)
    monkeypatch.setattr(nvidia, "NVIDIAEmbeddings", Recorder)


def test_clients_are_configured_from_settings(recorded_clients):
    settings = Settings(api_key="nvapi-test", temperature=0.5, max_tokens=321)
    assert providers.make_chat_model(settings).kwargs == {
        "model": settings.chat_model,
        "api_key": "nvapi-test",
        "temperature": 0.5,
        "max_completion_tokens": 321,
        "model_kwargs": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    assert providers.make_embeddings(settings).kwargs == {
        "model": settings.embedding_model,
        "api_key": "nvapi-test",
        "truncate": "END",
    }


@pytest.mark.parametrize(
    ("thinking", "expected"),
    [
        ("off", {"chat_template_kwargs": {"enable_thinking": False}}),
        ("on", {"chat_template_kwargs": {"enable_thinking": True}}),
        ("default", {}),
    ],
)
def test_thinking_setting_maps_to_chat_template_kwargs(recorded_clients, thinking, expected):
    chat = providers.make_chat_model(Settings(api_key="nvapi-test", thinking=thinking))
    assert chat.kwargs["model_kwargs"] == expected


def test_real_client_classes_accept_these_arguments():
    # Guards the Recorder tests above: the real classes take the same keyword arguments.
    # Uses a chat model id the client knows, so building it makes no network call.
    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    chat = ChatNVIDIA(
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        api_key="nvapi-test",
        temperature=0.5,
        max_completion_tokens=321,
        model_kwargs={"chat_template_kwargs": {"enable_thinking": False}},
    )
    assert (chat.temperature, chat.max_tokens) == (0.5, 321)


def test_clients_need_a_key():
    with pytest.raises(ConfigError):
        providers.make_chat_model(Settings())
    with pytest.raises(ConfigError):
        providers.make_embeddings(Settings())
