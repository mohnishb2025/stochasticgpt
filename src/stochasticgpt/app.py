"""Streamlit web app.

Start it with ``stochasticgpt ui`` (or ``streamlit run src/stochasticgpt/app.py``).
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from dotenv import find_dotenv, load_dotenv

from stochasticgpt import providers, service
from stochasticgpt.config import API_KEY_URL, ConfigError, Settings
from stochasticgpt.ingest import find_pdfs
from stochasticgpt.interactions import Feedback, InteractionLog, new_id
from stochasticgpt.service import NoDocumentsError, build_index, load_tutor
from stochasticgpt.tutor import Turn, Tutor
from stochasticgpt.vectorstore import StoreError, changed_sources, read_manifest

load_dotenv(find_dotenv(usecwd=True))
st.set_page_config(page_title="StochasticGPT", page_icon="🎲", layout="wide")


@st.cache_resource(show_spinner="Loading the index...")
def get_tutor(_settings: Settings, cache_key: str) -> Tutor:
    # Streamlit skips hashing arguments that start with "_"; `cache_key` decides reuse instead.
    # It includes the index build time, so a rebuilt index replaces the cached tutor.
    return load_tutor(_settings)


@st.cache_resource
def get_log(path: str | None) -> InteractionLog:
    # One log object per server process, so its lock covers every browser session.
    return InteractionLog(None if path is None else Path(path))


def conversation_turns(messages: list[dict]) -> list[Turn]:
    """Completed question/answer pairs from the on-screen conversation, oldest first.

    A question whose answer failed (no assistant message after it) is left out.
    """
    turns = []
    for asked, replied in zip(messages, messages[1:], strict=False):
        if asked["role"] == "user" and replied["role"] == "assistant":
            turns.append(Turn(asked["content"], replied["content"]))
    return turns


_RATINGS = {0: "down", 1: "up"}  # st.feedback("thumbs") returns 0 for thumbs down, 1 for up


def _save_rating(log: InteractionLog, interaction_id: str, key: str) -> None:
    log.write(Feedback(interaction_id, _RATINGS.get(st.session_state.get(key))))


def _save_comment(log: InteractionLog, interaction_id: str, key: str, comment_key: str) -> None:
    rating = _RATINGS.get(st.session_state.get(key))
    log.write(Feedback(interaction_id, rating, st.session_state.get(comment_key, "").strip()))


def feedback_controls(log: InteractionLog, interaction_id: str) -> None:
    """Thumbs up/down under an answer; thumbs down also asks what was wrong."""
    key = f"rating-{interaction_id}"
    st.feedback("thumbs", key=key, on_change=_save_rating, args=(log, interaction_id, key))
    if st.session_state.get(key) == 0:
        comment_key = f"comment-{interaction_id}"
        st.text_input(
            "What was wrong or missing? (optional, press Enter to send)",
            key=comment_key,
            on_change=_save_comment,
            args=(log, interaction_id, key, comment_key),
        )


def sidebar(settings: Settings) -> None:
    st.sidebar.header("Course material")
    pdfs = find_pdfs(settings.data_dir)
    st.sidebar.write(f"**{len(pdfs)}** PDF(s) in `{settings.data_dir}`")
    manifest = read_manifest(settings.index_dir)
    if manifest:
        st.sidebar.write(
            f"Index: **{manifest.num_chunks}** chunks from {len(manifest.documents)} file(s), "
            f"built {manifest.created_at}"
        )
        changed = changed_sources(manifest, settings.data_dir)
        if changed:
            st.sidebar.warning("PDFs changed since the last build: " + ", ".join(changed))
    else:
        st.sidebar.info("No index yet.")

    if st.sidebar.button("Build index" if not manifest else "Rebuild index", type="primary"):
        bar = st.sidebar.progress(0.0, text="Reading PDFs...")
        try:
            store, result = build_index(
                settings,
                on_file=lambda number, total, name: bar.progress(
                    (number - 1) / total, text=f"Reading {name} ({number}/{total})"
                ),
                progress=lambda done, total: bar.progress(
                    done / total, text=f"Embedding {done}/{total} chunks"
                ),
            )
        except (ConfigError, NoDocumentsError) as exc:
            st.sidebar.error(str(exc))
        except Exception as exc:
            if not providers.is_api_error(exc):
                raise
            st.sidebar.error(providers.explain_api_error(exc, settings))
        else:
            for name, reason in result.skipped:
                st.sidebar.warning(f"Skipped {name}: {reason}")
            st.sidebar.success(f"Indexed {store.manifest.num_chunks} chunks.")
            st.rerun()

    st.sidebar.divider()
    st.sidebar.caption(f"Chat model: `{settings.chat_model}`")
    st.sidebar.caption(f"Embedding model: `{settings.embedding_model}`")
    if settings.logging:
        st.sidebar.caption(
            f"Questions, answers and feedback are saved to `{settings.log_file}` for "
            "`stochasticgpt report`. Set STOCHASTICGPT_LOGGING=off to stop."
        )
    else:
        st.sidebar.caption("Question logging is off.")
    if st.sidebar.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()


def show_sources(hits) -> None:
    with st.expander(f"Sources ({len(hits)} excerpts)"):
        for number, hit in enumerate(hits, start=1):
            # Same numbering as the prompt, so [n] in the answer points at this entry. The file
            # name goes in a code span so Markdown never reinterprets characters in it.
            st.markdown(
                f"**[{number}]** {hit.chunk.heading or 'Document'} · PDF page {hit.chunk.page}"
                f" · `{hit.chunk.source}` · score {hit.score:.3f}"
            )
            st.text(hit.chunk.text)


def main() -> None:
    st.title("🎲 StochasticGPT")
    st.caption("A tutor for IND ENG 173 that answers from your course PDFs and cites its pages.")

    try:
        settings = Settings.from_env()
        settings.require_api_key()
    except ConfigError as exc:
        st.error(str(exc))
        st.markdown(f"Get a key: [{API_KEY_URL}]({API_KEY_URL})")
        st.stop()

    sidebar(settings)

    manifest = read_manifest(settings.index_dir)
    if manifest is None:
        st.info(
            f"Put your course PDFs in `{settings.data_dir}` and click **Build index** in the "
            "sidebar (open it with **>>** at the top left if it is hidden), or run "
            "`stochasticgpt ingest`."
        )
        st.stop()

    try:
        tutor = get_tutor(settings, f"{settings!r}|{manifest.created_at}")  # repr hides the key
    except StoreError as exc:
        st.error(str(exc))
        st.stop()

    log = get_log(str(settings.log_file) if settings.logging else None)
    st.session_state.setdefault("session_id", new_id())
    st.session_state.setdefault("messages", [])
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                show_sources(message["sources"])
            if message.get("id") and log.enabled:
                feedback_controls(log, message["id"])

    question = st.chat_input("Ask about Markov chains, Poisson processes, queues...")
    if not question:
        return

    history = conversation_turns(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            interaction_id, hits, stream = service.answer(
                tutor,
                question,
                settings,
                log,
                interface="web",
                session_id=st.session_state.session_id,
                history=history,
            )
            answer = st.write_stream(stream)
        except StoreError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            if not providers.is_api_error(exc):
                raise
            st.error(providers.explain_api_error(exc, settings))
            return
        if hits:
            show_sources(hits)
        if log.enabled:
            feedback_controls(log, interaction_id)
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": hits, "id": interaction_id}
    )


main()
