"""Clients for the NVIDIA-hosted models, plus helpers to explain their failures."""

from __future__ import annotations

import json
import re
import urllib.request
import warnings

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from .config import API_KEY_URL, MODELS_URL, NVIDIA_BASE_URL, Settings

# The NVIDIA client ships a table of model metadata. For newer ids that are not in it, it warns
# "type is unknown and inference may fail" when the client is built. Whether a model works is
# checked with real calls instead (`stochasticgpt doctor --live`), so that warning is muted.
_UNKNOWN_MODEL_WARNING = r".*type is unknown and inference may fail"


def make_embeddings(settings: Settings) -> Embeddings:
    from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_UNKNOWN_MODEL_WARNING)
        # truncate="END" trims over-long inputs instead of failing the whole request.
        return NVIDIAEmbeddings(
            model=settings.embedding_model,
            api_key=settings.require_api_key(),
            truncate="END",
        )


def make_chat_model(settings: Settings) -> BaseChatModel:
    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    model_kwargs = {}
    if settings.thinking != "default":
        model_kwargs["chat_template_kwargs"] = {"enable_thinking": settings.thinking == "on"}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_UNKNOWN_MODEL_WARNING)
        return ChatNVIDIA(
            model=settings.chat_model,
            api_key=settings.require_api_key(),
            temperature=settings.temperature,
            max_completion_tokens=settings.max_tokens,
            model_kwargs=model_kwargs,
        )


def list_catalog_models(timeout: float = 10.0) -> set[str]:
    """Ids of the models NVIDIA's API currently lists. This endpoint needs no API key."""
    with urllib.request.urlopen(f"{NVIDIA_BASE_URL}/models", timeout=timeout) as response:
        payload = json.load(response)
    return {model["id"] for model in payload.get("data", [])}


_STATUS = re.compile(r"\[(\d{3})\]")


def is_api_error(exc: BaseException) -> bool:
    """True for failures talking to NVIDIA, as opposed to bugs in this program.

    The NVIDIA client raises a plain ``Exception`` whose message starts with ``[status]`` for
    HTTP errors; connection problems surface as ``OSError`` subclasses (requests, urllib).
    """
    return type(exc) is Exception or isinstance(exc, OSError)


def explain_api_error(exc: BaseException, settings: Settings) -> str:
    """Turn an exception from the NVIDIA client into a message that says what to do next."""
    match = _STATUS.search(str(exc))
    status = int(match.group(1)) if match else None
    if status in (401, 403):
        return (
            f"NVIDIA rejected the API key (HTTP {status}). Keys can expire or be revoked: "
            f"create a new one at {API_KEY_URL} and update NVIDIA_API_KEY in your .env file."
        )
    if status == 404:
        return (
            "NVIDIA could not find one of the configured models (HTTP 404); it may have been "
            f"retired. Chat model: {settings.chat_model!r}, embedding model: "
            f"{settings.embedding_model!r}. Run `stochasticgpt doctor` to check them, and set "
            "STOCHASTICGPT_CHAT_MODEL / STOCHASTICGPT_EMBEDDING_MODEL to a model listed on "
            f"{MODELS_URL}."
        )
    if status == 429:
        return "NVIDIA rate-limited the request (HTTP 429). Wait a minute and try again."
    if status is not None and status >= 500:
        return f"NVIDIA's API returned a server error (HTTP {status}). Try again shortly."
    return f"Request to NVIDIA failed: {exc}"
