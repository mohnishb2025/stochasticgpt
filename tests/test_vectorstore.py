import json
from pathlib import Path

import pytest

from conftest import KeywordEmbeddings, make_pdf
from stochasticgpt.ingest import Chunk, ingest_directory
from stochasticgpt.vectorstore import (
    CHUNKS_FILE,
    INDEX_FILE,
    MANIFEST_FILE,
    IndexMismatchError,
    IndexNotFoundError,
    VectorStore,
    changed_sources,
    read_manifest,
)


def build(data_dir: Path, embeddings=None, model="fake/keyword-embed") -> VectorStore:
    result = ingest_directory(data_dir, chunk_size=200, chunk_overlap=20)
    return VectorStore.build(
        result.chunks,
        embeddings or KeywordEmbeddings(),
        embedding_model=model,
        chunk_size=200,
        chunk_overlap=20,
        documents=result.files,
    )


def test_search_ranks_the_relevant_chunk_first(textbook_dir: Path):
    store = build(textbook_dir)
    hits = store.search("What is a Markov chain transition matrix?", KeywordEmbeddings(), k=3)
    assert hits[0].chunk.source == "chapter4.pdf" and hits[0].chunk.page == 1
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert all(-1.0001 <= h.score <= 1.0001 for h in hits)  # cosine similarity


def test_k_larger_than_index_returns_every_chunk(textbook_dir: Path):
    store = build(textbook_dir)
    assert len(store.search("poisson", KeywordEmbeddings(), k=50)) == len(store.chunks)


def test_build_embeds_in_batches_and_reports_progress(tmp_path: Path):
    chunks = [Chunk(i, "a.pdf", 1, f"text number {i}") for i in range(130)]
    embeddings = KeywordEmbeddings()
    seen = []
    VectorStore.build(
        chunks,
        embeddings,
        embedding_model="m",
        chunk_size=200,
        chunk_overlap=0,
        documents=[],
        progress=lambda done, total: seen.append((done, total)),
    )
    assert embeddings.document_calls == 3  # batches of 64
    assert seen == [(64, 130), (128, 130), (130, 130)]


def test_build_with_no_chunks_fails_clearly():
    with pytest.raises(ValueError, match="no text chunks"):
        VectorStore.build(
            [],
            KeywordEmbeddings(),
            embedding_model="m",
            chunk_size=200,
            chunk_overlap=0,
            documents=[],
        )


def test_save_and_load_round_trip(tmp_path: Path, textbook_dir: Path):
    store = build(textbook_dir)
    index_dir = tmp_path / "index"
    store.save(index_dir)
    assert {p.name for p in index_dir.iterdir()} == {INDEX_FILE, CHUNKS_FILE, MANIFEST_FILE}

    loaded = VectorStore.load(index_dir, "fake/keyword-embed")
    assert loaded.chunks == store.chunks
    assert loaded.manifest == store.manifest
    question = "exponential interarrival times of a Poisson process"
    before = store.search(question, KeywordEmbeddings(), k=2)
    after = loaded.search(question, KeywordEmbeddings(), k=2)
    assert [h.chunk for h in before] == [h.chunk for h in after]


def test_manifest_and_chunk_files_follow_the_documented_schema(tmp_path: Path, textbook_dir: Path):
    build(textbook_dir).save(tmp_path / "index")
    manifest = json.loads((tmp_path / "index" / MANIFEST_FILE).read_text())
    assert set(manifest) == {
        "schema_version",
        "embedding_model",
        "dimension",
        "chunk_size",
        "chunk_overlap",
        "num_chunks",
        "created_at",
        "documents",
    }
    assert set(manifest["documents"][0]) == {"file", "sha256", "pages", "chapter", "title"}
    lines = (tmp_path / "index" / CHUNKS_FILE).read_text(encoding="utf-8").splitlines()
    assert len(lines) == manifest["num_chunks"]
    first = json.loads(lines[0])
    assert set(first) == {"id", "source", "page", "text", "chapter", "title"}
    assert first["id"] == 0 and first["chapter"] == 4 and first["title"] == "Markov Chains"


def test_save_works_on_a_non_ascii_path(tmp_path: Path, textbook_dir: Path):
    index_dir = tmp_path / "índice-δ"
    build(textbook_dir).save(index_dir)
    assert VectorStore.load(index_dir, "fake/keyword-embed").manifest.num_chunks > 0


def test_load_without_index_raises_not_found(tmp_path: Path):
    with pytest.raises(IndexNotFoundError, match="stochasticgpt ingest"):
        VectorStore.load(tmp_path / "missing", "m")


def test_half_written_index_without_manifest_counts_as_missing(tmp_path: Path, textbook_dir: Path):
    build(textbook_dir).save(tmp_path / "index")
    (tmp_path / "index" / MANIFEST_FILE).unlink()
    assert read_manifest(tmp_path / "index") is None
    with pytest.raises(IndexNotFoundError):
        VectorStore.load(tmp_path / "index", "fake/keyword-embed")


def test_load_refuses_an_index_built_with_another_embedding_model(tmp_path, textbook_dir):
    build(textbook_dir).save(tmp_path / "index")
    with pytest.raises(IndexMismatchError, match="different models"):
        VectorStore.load(tmp_path / "index", "nvidia/some-other-embedder")


def test_load_refuses_an_unknown_schema_version(tmp_path, textbook_dir):
    build(textbook_dir).save(tmp_path / "index")
    path = tmp_path / "index" / MANIFEST_FILE
    data = json.loads(path.read_text())
    data["schema_version"] = 99
    path.write_text(json.dumps(data))
    with pytest.raises(IndexMismatchError, match="v99"):
        VectorStore.load(tmp_path / "index", "fake/keyword-embed")


def test_search_with_wrong_dimension_embedder_raises(textbook_dir):
    store = build(textbook_dir, KeywordEmbeddings(dimension=256))
    with pytest.raises(IndexMismatchError, match="dimensions"):
        store.search("markov", KeywordEmbeddings(dimension=128), k=2)


def test_changed_sources_detects_added_removed_and_edited_files(tmp_path, textbook_dir):
    manifest = build(textbook_dir).manifest
    assert changed_sources(manifest, textbook_dir) == []

    make_pdf(textbook_dir / "chapter5.pdf", ["edited contents"])
    (textbook_dir / "queues" / "chapter8.pdf").unlink()
    make_pdf(textbook_dir / "chapter9.pdf", ["new chapter"])
    assert changed_sources(manifest, textbook_dir) == [
        "chapter9.pdf",
        "queues/chapter8.pdf",
        "chapter5.pdf",
    ]
