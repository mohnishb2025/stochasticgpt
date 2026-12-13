"""The two operations the CLI and the web app share: build the index, and load a ready tutor."""

from __future__ import annotations

from collections.abc import Callable

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from . import providers
from .config import Settings
from .ingest import IngestResult, ingest_directory
from .tutor import Tutor
from .vectorstore import VectorStore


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
    )
