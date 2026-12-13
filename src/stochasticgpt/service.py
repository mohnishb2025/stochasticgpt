"""Operations the CLI and the web app share: build the index, load a tutor, answer and log."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from . import providers
from .config import Settings
from .ingest import IngestResult, ingest_directory
from .interactions import Interaction, InteractionLog, source_record
from .tutor import EMPTY_REPLY_ANSWER, Turn, Tutor
from .vectorstore import Hit, VectorStore


class NoDocumentsError(RuntimeError):
    pass


def build_index(
    settings: Settings,
    embeddings: Embeddings | None = None,
    progress: Callable[[int, int], None] | None = None,
    on_file: Callable[[int, int, str], None] | None = None,
) -> tuple[VectorStore, IngestResult]:
    """Read the PDFs in ``settings.data_dir``, embed them, and save a fresh index.

    ``on_file`` reports PDF reading (file number, total, name); ``progress`` reports embedding
    (chunks done, total).
    """
    result = ingest_directory(
        settings.data_dir, settings.chunk_size, settings.chunk_overlap, on_file=on_file
    )
    if not result.chunks:
        detail = "".join(f"\n  - {name}: {reason}" for name, reason in result.skipped)
        raise NoDocumentsError(
            f"No readable PDFs found in {settings.data_dir.resolve()}. "
            f"Copy your course PDFs there and try again.{detail}"
        )
    store = VectorStore.build(
        result.chunks,
        embeddings or providers.make_embeddings(settings),
        embedding_model=settings.embedding_model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        documents=result.files,
        progress=progress,
    )
    store.save(settings.index_dir)
    return store, result


def load_tutor(
    settings: Settings,
    embeddings: Embeddings | None = None,
    llm: BaseChatModel | None = None,
) -> Tutor:
    """Load the saved index and wire it to the embedding and chat models."""
    store = VectorStore.load(settings.index_dir, settings.embedding_model)
    return Tutor(
        store=store,
        embeddings=embeddings or providers.make_embeddings(settings),
        llm=llm or providers.make_chat_model(settings),
        top_k=settings.top_k,
        history_turns=settings.history_turns,
    )


def open_log(settings: Settings) -> InteractionLog:
    """The interaction log configured by ``STOCHASTICGPT_LOGGING`` / ``STOCHASTICGPT_LOG_FILE``."""
    return InteractionLog(settings.log_file if settings.logging else None)


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def answer(
    tutor: Tutor,
    question: str,
    settings: Settings,
    log: InteractionLog,
    *,
    interface: str,
    session_id: str,
    history: list[Turn] | None = None,
) -> tuple[str, list[Hit], Iterator[str]]:
    """Rewrite a follow-up, retrieve, then stream the answer; record it all in ``log``.

    ``history`` is the conversation so far (oldest first); the tutor uses its last
    ``history_turns`` turns. Returns ``(interaction_id, hits, stream)``. The record is written
    once the stream has been consumed, has failed, or was abandoned, so it holds the answer
    text and every timing. A failure while rewriting or retrieving is recorded too, then
    re-raised.
    """
    record = Interaction(
        question=question,
        interface=interface,
        session_id=session_id,
        chat_model=settings.chat_model,
        embedding_model=settings.embedding_model,
        thinking=settings.thinking,
        top_k=settings.top_k,
        search_query=question,
        history_turns=len(tutor.recent(history)),
    )
    start = time.perf_counter()
    try:
        record.search_query = tutor.rewrite(question, history)
        record.rewrite_ms = _ms(start)
        start = time.perf_counter()
        hits = tutor.retrieve(question, record.search_query)
    except Exception as exc:
        record.outcome, record.error, record.retrieval_ms = "error", str(exc)[:500], _ms(start)
        log.write(record)
        raise
    record.retrieval_ms = _ms(start)
    record.sources = [source_record(rank, hit) for rank, hit in enumerate(hits, start=1)]

    def stream() -> Iterator[str]:
        parts: list[str] = []
        started = time.perf_counter()
        try:
            for piece in tutor.stream(question, hits, history):
                parts.append(piece)
                yield piece
        except GeneratorExit:
            # The consumer stopped reading before the end (page reloaded, new question asked
            # while streaming): the answer in the log is only the part that was shown.
            record.outcome = "interrupted"
            raise
        except Exception as exc:
            record.outcome, record.error = "error", str(exc)[:500]
            raise
        else:
            text = "".join(parts).strip()
            if not hits:
                record.outcome = "no_context"
            elif text == EMPTY_REPLY_ANSWER:
                record.outcome = "empty_reply"
        finally:
            record.answer = "".join(parts)
            record.answer_ms = _ms(started)
            log.write(record)

    return record.id, hits, stream()
