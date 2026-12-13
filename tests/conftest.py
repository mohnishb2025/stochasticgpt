"""Shared fixtures. Every test here runs offline: models are replaced by small fakes."""

from __future__ import annotations

import os
import re
import zlib
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

from stochasticgpt import providers
from stochasticgpt.config import Settings


def make_pdf(path: Path, pages: list[str]) -> Path:
    """Write a minimal valid PDF of Helvetica text.

    Each item of ``pages`` is one page; a newline in it starts a new line, "" is a blank page.
    """
    objects: list[bytes] = []
    kids = []
    font_id = 3 + 2 * len(pages)
    for i, text in enumerate(pages):
        page_id, content_id = 3 + 2 * i, 4 + 2 * i
        kids.append(f"{page_id} 0 R")
        lines = []
        for row, line in enumerate(text.split("\n") if text else []):
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            lines.append(f"BT /F1 12 Tf 72 {720 - 16 * row} Td ({escaped}) Tj ET")
        stream = "\n".join(lines).encode()
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objects.insert(0, f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>".encode())
    objects.insert(0, b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode()
    out += f"startxref\n{xref}\n%%EOF\n".encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path


class KeywordEmbeddings(Embeddings):
    """Bag-of-words vectors: texts that share words get a higher cosine similarity."""

    def __init__(self, dimension: int = 256, model: str = "fake/keyword-embed") -> None:
        self.dimension = dimension
        self.model = model
        self.document_calls = 0
        self.query_calls = 0

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in re.findall(r"[a-z]+", text.lower()):
            if len(word) > 2:
                vector[zlib.crc32(word.encode()) % self.dimension] += 1.0
        vector[0] += 1e-3  # never all zeros
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._embed(text)


class RecordingChatModel(BaseChatModel):
    """Replies with a fixed text and remembers the messages it was sent."""

    reply: str = "A Poisson process counts events. [1]"
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    # Replies for non-streaming calls (the follow-up rewrite), used in order; then `reply`.
    invoke_replies: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "recording-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        text = self.invoke_replies.pop(0) if self.invoke_replies else self.reply
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(list(messages))
        if not self.reply:  # like a reasoning model that never got past its reasoning
            yield ChatGenerationChunk(message=AIMessageChunk(content=""))
            return
        for word in self.reply.split(" "):
            yield ChatGenerationChunk(message=AIMessageChunk(content=word + " "))


# First pages follow the textbook's layout (title lines, then "N.1 ..."), so chapters are detected.
TEXTBOOK = {
    "chapter4.pdf": [
        "Markov Chains\n4.1 Introduction\n"
        "A Markov chain is a stochastic process whose next state depends only on the "
        "current state. The transition probability matrix P holds the one step probabilities.",
        "",  # blank page: must be skipped
        "A state is recurrent if the chain returns to it with probability one.",
    ],
    "chapter5.pdf": [
        "The Exponential Distribution\nand the Poisson Process\n5.1 Introduction\n"
        "The exponential distribution is memoryless. A Poisson process counts events that "
        "occur at rate lambda; interarrival times are exponential.",
    ],
    "queues/chapter8.pdf": [
        "Queueing Theory\n8.1 Introduction\n"
        "Queueing theory studies waiting lines. In the M/M/1 queue arrivals are Poisson and "
        "service times are exponential with a single server.",
    ],
}


@pytest.fixture
def textbook_dir(tmp_path: Path) -> Path:
    data = tmp_path / "data" / "textbook"
    for name, pages in TEXTBOOK.items():
        make_pdf(data / name, pages)
    return data


@pytest.fixture
def settings(tmp_path: Path, textbook_dir: Path) -> Settings:
    return Settings(
        api_key="nvapi-test",
        embedding_model="fake/keyword-embed",
        data_dir=textbook_dir,
        index_dir=tmp_path / "index",
        chunk_size=200,
        chunk_overlap=20,
        top_k=2,
    )


@pytest.fixture
def fake_models(monkeypatch: pytest.MonkeyPatch):
    """Route every model the app builds to the fakes, and return them."""
    embeddings = KeywordEmbeddings()
    chat = RecordingChatModel()
    monkeypatch.setattr(providers, "make_embeddings", lambda settings: embeddings)
    monkeypatch.setattr(providers, "make_chat_model", lambda settings: chat)
    return embeddings, chat


@pytest.fixture
def project_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, textbook_dir: Path) -> Path:
    """Run from a temporary project root whose environment points at the test textbook."""
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith("STOCHASTICGPT_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("STOCHASTICGPT_EMBEDDING_MODEL", "fake/keyword-embed")
    monkeypatch.setenv("STOCHASTICGPT_DATA_DIR", str(textbook_dir))
    monkeypatch.setenv("STOCHASTICGPT_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("STOCHASTICGPT_CHUNK_SIZE", "200")
    monkeypatch.setenv("STOCHASTICGPT_CHUNK_OVERLAP", "20")
    monkeypatch.setenv("STOCHASTICGPT_TOP_K", "2")
    return tmp_path
