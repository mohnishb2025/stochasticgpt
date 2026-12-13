"""End-to-end check against the real NVIDIA API.

Skipped by default. Run it with a valid key in .env:

    STOCHASTICGPT_LIVE_TESTS=1 pytest -m live
"""

import os
from dataclasses import replace

import pytest
from dotenv import find_dotenv, load_dotenv

from stochasticgpt.config import Settings
from stochasticgpt.service import build_index, load_tutor

load_dotenv(find_dotenv(usecwd=True))

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("STOCHASTICGPT_LIVE_TESTS") != "1" or not os.getenv("NVIDIA_API_KEY"),
        reason="set STOCHASTICGPT_LIVE_TESTS=1 and NVIDIA_API_KEY to call the real API",
    ),
]


def test_real_models_answer_from_the_index(tmp_path, textbook_dir):
    settings = replace(
        Settings.from_env(),
        data_dir=textbook_dir,
        index_dir=tmp_path / "index",
        chunk_size=200,
        chunk_overlap=20,
        top_k=2,
    )
    store, _ = build_index(settings)
    assert store.manifest.num_chunks >= 3

    answer = load_tutor(settings).ask(
        "How are interarrival times in a Poisson process distributed?"
    )
    assert answer.sources[0].chunk.source == "chapter5.pdf"
    assert "exponential" in answer.text.lower()
