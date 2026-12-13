"""A small on-disk vector store: a FAISS index plus a JSON Lines table of the chunks it holds.

Layout of an index directory::

    index/
      index.faiss     FAISS IndexFlatIP over L2-normalised embeddings (inner product = cosine)
      chunks.jsonl    one chunk per line; line i is the chunk behind vector i
      manifest.json   what built the index: embedding model, chunking, source file hashes

``manifest.json`` is written last, so a build that crashed half way leaves no manifest and is
treated as "no index" instead of being loaded in a broken state.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
from langchain_core.embeddings import Embeddings

from .ingest import Chunk, SourceFile, find_pdfs, relative_name, sha256_file

SCHEMA_VERSION = 2  # v2: chapter and title on chunks and documents, headings embedded
INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"
EMBED_BATCH_SIZE = 64


class StoreError(RuntimeError):
    """Base class for problems with the on-disk index."""


class IndexNotFoundError(StoreError):
    pass


class IndexMismatchError(StoreError):
    pass


@dataclass(frozen=True)
class Manifest:
    schema_version: int
    embedding_model: str
    dimension: int
    chunk_size: int
    chunk_overlap: int
    num_chunks: int
    created_at: str
    documents: list[SourceFile] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> Manifest:
        data = json.loads(text)
        data["documents"] = [SourceFile(**d) for d in data.get("documents", [])]
        return cls(**data)


@dataclass(frozen=True)
class Hit:
    """One retrieved chunk and its cosine similarity to the question (higher is closer)."""

    chunk: Chunk
    score: float


def embedding_text(chunk: Chunk) -> str:
    """The text that is embedded for a chunk: its chapter heading, then the chunk itself.

    Page text rarely says which chapter it belongs to, so without the heading a question such
    as "summarise chapter 8" matched chunks from other chapters. Only the vector sees the
    heading; ``chunk.text`` (what is shown and sent to the chat model) stays unchanged.
    """
    return f"{chunk.heading}\n{chunk.text}" if chunk.heading else chunk.text


def _normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    faiss.normalize_L2(vectors)
    return vectors


def read_manifest(index_dir: Path) -> Manifest | None:
    path = index_dir / MANIFEST_FILE
    if not path.is_file():
        return None
    return Manifest.from_json(path.read_text(encoding="utf-8"))


def changed_sources(manifest: Manifest, data_dir: Path) -> list[str]:
    """Files added, removed or edited in ``data_dir`` since the index was built."""
    indexed = {d.file: d.sha256 for d in manifest.documents}
    current = {relative_name(p, data_dir): p for p in find_pdfs(data_dir)}
    changed = sorted(set(indexed) ^ set(current))
    changed += sorted(
        name for name in set(indexed) & set(current) if sha256_file(current[name]) != indexed[name]
    )
    return changed


class VectorStore:
    def __init__(self, index: faiss.Index, chunks: list[Chunk], manifest: Manifest) -> None:
        if index.ntotal != len(chunks):
            raise IndexMismatchError(
                f"Index holds {index.ntotal} vectors but {len(chunks)} chunks; rebuild it."
            )
        self.index = index
        self.chunks = chunks
        self.manifest = manifest

    @classmethod
    def build(
        cls,
        chunks: Sequence[Chunk],
        embeddings: Embeddings,
        *,
        embedding_model: str,
        chunk_size: int,
        chunk_overlap: int,
        documents: Sequence[SourceFile],
        progress: Callable[[int, int], None] | None = None,
    ) -> VectorStore:
        """Embed every chunk and put the vectors in a fresh FAISS index."""
        if not chunks:
            raise ValueError("Nothing to index: no text chunks were produced.")
        batches = []
        for start in range(0, len(chunks), EMBED_BATCH_SIZE):
            batch = chunks[start : start + EMBED_BATCH_SIZE]
            texts = [embedding_text(c) for c in batch]
            batches.append(np.asarray(embeddings.embed_documents(texts)))
            if progress:
                progress(min(start + EMBED_BATCH_SIZE, len(chunks)), len(chunks))
        vectors = _normalise(np.vstack(batches))
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        manifest = Manifest(
            schema_version=SCHEMA_VERSION,
            embedding_model=embedding_model,
            dimension=int(vectors.shape[1]),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            num_chunks=len(chunks),
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            documents=list(documents),
        )
        return cls(index, list(chunks), manifest)

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        (index_dir / MANIFEST_FILE).unlink(missing_ok=True)  # mark "in progress"
        # serialize_index + write_bytes instead of faiss.write_index: the latter cannot open
        # paths with non-ASCII characters on Windows.
        (index_dir / INDEX_FILE).write_bytes(faiss.serialize_index(self.index).tobytes())
        with (index_dir / CHUNKS_FILE).open("w", encoding="utf-8") as fh:
            for chunk in self.chunks:
                fh.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
        (index_dir / MANIFEST_FILE).write_text(self.manifest.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: Path, embedding_model: str) -> VectorStore:
        """Load an index, refusing one built with a different embedding model."""
        manifest = read_manifest(index_dir)
        if manifest is None:
            raise IndexNotFoundError(
                f"No index found in {index_dir}. Run `stochasticgpt ingest` first."
            )
        if manifest.schema_version != SCHEMA_VERSION:
            raise IndexMismatchError(
                f"Index format v{manifest.schema_version} is not supported (expected "
                f"v{SCHEMA_VERSION}). Run `stochasticgpt ingest` to rebuild it."
            )
        if manifest.embedding_model != embedding_model:
            raise IndexMismatchError(
                f"Index was built with {manifest.embedding_model!r} but the configured embedding "
                f"model is {embedding_model!r}. Vectors from different models cannot be compared; "
                "run `stochasticgpt ingest` to rebuild the index."
            )
        raw = np.frombuffer((index_dir / INDEX_FILE).read_bytes(), dtype=np.uint8)
        index = faiss.deserialize_index(raw)
        with (index_dir / CHUNKS_FILE).open(encoding="utf-8") as fh:
            chunks = [Chunk(**json.loads(line)) for line in fh if line.strip()]
        return cls(index, chunks, manifest)

    @property
    def chapters(self) -> set[int]:
        """Chapter numbers present in the index."""
        return {c.chapter for c in self.chunks if c.chapter is not None}

    def search(
        self,
        query: str,
        embeddings: Embeddings,
        k: int,
        chapters: set[int] | None = None,
    ) -> list[Hit]:
        """Return the ``k`` chunks closest to ``query``, best first.

        With ``chapters``, only chunks from those chapters are returned. The flat index has no
        filtered search, so this ranks every vector and filters the ranking: exact, and cheap at
        textbook size (a few thousand vectors).
        """
        vector = _normalise(np.asarray([embeddings.embed_query(query)]))
        if vector.shape[1] != self.index.d:
            raise IndexMismatchError(
                f"Query embedding has {vector.shape[1]} dimensions but the index has "
                f"{self.index.d}. Run `stochasticgpt ingest` to rebuild the index."
            )
        depth = self.index.ntotal if chapters else min(k, self.index.ntotal)
        scores, ids = self.index.search(vector, depth)
        hits = [
            Hit(chunk=self.chunks[i], score=float(s))
            for s, i in zip(scores[0], ids[0], strict=True)
            if i != -1 and (not chapters or self.chunks[i].chapter in chapters)
        ]
        return hits[:k]
