"""Drive the real Streamlit script headlessly with streamlit.testing (no browser, fake models)."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import stochasticgpt

APP = str(Path(stochasticgpt.__file__).with_name("app.py"))


@pytest.fixture
def app(project_env, fake_models):
    st.cache_resource.clear()  # the tutor is cached per process; start each test cold
    yield AppTest.from_file(APP, default_timeout=30)
    st.cache_resource.clear()


def test_missing_key_shows_how_to_get_one(app, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "")
    app.run()
    assert not app.exception
    assert "NVIDIA_API_KEY is not set" in app.error[0].value
    assert any("build.nvidia.com" in m.value for m in app.markdown)


def test_no_index_tells_the_user_to_build_one(app):
    app.run()
    assert not app.exception
    assert "Build index" in app.info[0].value
    assert "**3** PDF(s)" in app.sidebar.markdown[0].value


def test_build_index_then_ask_a_question(app, fake_models):
    _, chat = fake_models
    app.run()
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert any("chunks from 3 file(s)" in m.value for m in app.sidebar.markdown)

    app.chat_input[0].set_value("What is a Poisson process?").run()
    assert not app.exception
    assert len(chat.calls) == 1
    roles = [m.name for m in app.chat_message]
    assert roles == ["user", "assistant"]
    assert "A Poisson process counts events." in app.chat_message[1].markdown[0].value
    assert app.expander[0].label.startswith("Sources (2 excerpts)")
    labels = [m.value for m in app.expander[0].markdown]
    assert labels[0].startswith("**[1]** Chapter ") and " · PDF page " in labels[0]
    assert "`" in labels[0] and "score" in labels[0]
    assert labels[1].startswith("**[2]** Chapter ")


def test_api_error_is_shown_not_raised(app, monkeypatch):
    from stochasticgpt import providers

    class RejectingChat:
        def stream(self, messages):
            raise Exception("[403] Forbidden")

    monkeypatch.setattr(providers, "make_chat_model", lambda s: RejectingChat())
    app.run()
    app.sidebar.button[0].click().run()
    app.chat_input[0].set_value("hello").run()
    assert not app.exception
    assert "NVIDIA rejected the API key" in app.error[0].value


def test_questions_and_feedback_are_logged(app, project_env):
    import json

    app.run()
    app.sidebar.button[0].click().run()
    app.chat_input[0].set_value("What is a Poisson process?").run()
    assert not app.exception
    assert any("interactions.jsonl" in c.value for c in app.sidebar.caption)

    app.feedback[0].set_value(0).run()  # thumbs down
    assert not app.exception
    app.text_input[0].set_value("Too short, no derivation").run()
    assert not app.exception

    path = project_env / "logs" / "interactions.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    interaction = records[0]
    assert interaction["type"] == "interaction" and interaction["interface"] == "web"
    assert interaction["question"] == "What is a Poisson process?"
    feedback = [r for r in records if r["type"] == "feedback"]
    assert feedback[0] == {**feedback[0], "interaction_id": interaction["id"], "rating": "down"}
    assert feedback[-1]["comment"] == "Too short, no derivation"


def test_a_follow_up_in_the_web_app_gets_the_conversation(app, fake_models, project_env):
    import json

    _, chat = fake_models
    app.run()
    app.sidebar.button[0].click().run()
    app.chat_input[0].set_value("go into detail of chapter 4").run()
    chat.invoke_replies = ["<query>Explain recurrent states of Markov chains (chapter 4)</query>"]
    app.chat_input[0].set_value("explain this like i am three").run()
    assert not app.exception

    rewrite_call = chat.calls[1]  # call 0 answered the first question
    assert "Student: go into detail of chapter 4" in rewrite_call[1].content
    answer_call = chat.calls[2]
    assert answer_call[1].content == "go into detail of chapter 4"

    lines = (project_env / "logs" / "interactions.jsonl").read_text(encoding="utf-8")
    first, second = [json.loads(line) for line in lines.splitlines()]
    assert first["history_turns"] == 0 and first["search_query"] == first["question"]
    assert second["history_turns"] == 1
    assert second["search_query"] == "Explain recurrent states of Markov chains (chapter 4)"
