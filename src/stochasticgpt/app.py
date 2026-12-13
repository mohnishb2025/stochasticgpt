"""Streamlit web app.

Start it with ``stochasticgpt ui`` (or ``streamlit run src/stochasticgpt/app.py``).
"""

from __future__ import annotations

import streamlit as st
from dotenv import find_dotenv, load_dotenv

from stochasticgpt import providers
from stochasticgpt.config import API_KEY_URL, ConfigError, Settings
from stochasticgpt.ingest import find_pdfs
from stochasticgpt.service import NoDocumentsError, build_index, load_tutor
from stochasticgpt.tutor import Tutor
from stochasticgpt.vectorstore import StoreError, changed_sources, read_manifest

load_dotenv(find_dotenv(usecwd=True))
st.set_page_config(page_title="StochasticGPT", page_icon="🎲", layout="wide")


@st.cache_resource(show_spinner="Loading the index...")
def get_tutor(_settings: Settings, cache_key: str) -> Tutor:
    # Streamlit skips hashing arguments that start with "_"; `cache_key` decides reuse instead.
    # It includes the index build time, so a rebuilt index replaces the cached tutor.
    return load_tutor(_settings)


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
    if st.sidebar.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()


def show_sources(hits) -> None:
    with st.expander(f"Sources ({len(hits)} excerpts)"):
        for number, hit in enumerate(hits, start=1):
            # Same numbering as the prompt, so [n] in the answer points at this entry. The file
            # name goes in a code span so Markdown never reinterprets characters in it.
            st.markdown(
                f"**[{number}]** `{hit.chunk.source}` · PDF page {hit.chunk.page} · "
                f"score {hit.score:.3f}"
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

    st.session_state.setdefault("messages", [])
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                show_sources(message["sources"])

    question = st.chat_input("Ask about Markov chains, Poisson processes, queues...")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            hits = tutor.retrieve(question)
            answer = st.write_stream(tutor.stream(question, hits))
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
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": hits})


main()
