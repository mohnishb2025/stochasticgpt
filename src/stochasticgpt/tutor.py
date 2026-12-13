"""The retrieval-augmented tutor: retrieve course excerpts, then ask the chat model to explain."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from .vectorstore import Hit, VectorStore

SYSTEM_PROMPT = """\
You are StochasticGPT, a patient tutor for IND ENG 173: Introduction to Stochastic Processes \
at UC Berkeley.

Rules:
- Answer using only the course excerpts provided in the user's message. If they do not contain \
what is needed, say so plainly instead of guessing.
- Explain step by step, the way a strong classmate would explain it to a college student \
taking the course: define the terms you use, show each step of any derivation, and finish with \
a one-line summary.
- Write math in LaTeX: $...$ inline and $$...$$ for display equations.
- Each excerpt starts with its number in square brackets, then its file and PDF page. Cite the \
excerpts you rely on by number only, for example [1] or [2][3]. Never cite a number that does \
not appear in the excerpts.
"""

EMPTY_REPLY_ANSWER = (
    "The model returned no answer text. Reasoning models can spend the whole token budget "
    "thinking: raise STOCHASTICGPT_MAX_TOKENS, or set STOCHASTICGPT_THINKING=off."
)

NO_CONTEXT_ANSWER = (
    "I couldn't find anything in the indexed course material for that question. "
    "Try rephrasing it, or check that the right PDFs were ingested."
)


def source_label(number: int, hit: Hit) -> str:
    """How excerpt ``number`` (1-based) is labelled, both in the prompt and in source lists.

    The model cites only the number: copying a short number is far more reliable than copying
    file names, and the number maps back to the exact file and page shown under the answer.
    """
    return f"[{number}] {hit.chunk.source}, PDF page {hit.chunk.page}"


def build_messages(question: str, hits: list[Hit]) -> list[BaseMessage]:
    excerpts = "\n\n".join(
        f"{source_label(n, h)}\n{h.chunk.text}" for n, h in enumerate(hits, start=1)
    )
    user = f"Course excerpts:\n<excerpts>\n{excerpts}\n</excerpts>\n\nQuestion: {question}"
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user)]


def _text(content: object) -> str:
    """Chat model content can be a string or a list of content blocks; keep the text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part if isinstance(part, str) else str(part.get("text", ""))
            for part in content
            if isinstance(part, str) or (isinstance(part, dict) and part.get("type") == "text")
        )
    return str(content)


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Hit] = field(default_factory=list)


class Tutor:
    def __init__(
        self,
        store: VectorStore,
        embeddings: Embeddings,
        llm: BaseChatModel,
        top_k: int = 4,
    ) -> None:
        self.store = store
        self.embeddings = embeddings
        self.llm = llm
        self.top_k = top_k

    def retrieve(self, question: str) -> list[Hit]:
        return self.store.search(question, self.embeddings, self.top_k)

    def stream(self, question: str, hits: list[Hit]) -> Iterator[str]:
        """Yield the answer text as the model generates it."""
        if not hits:
            yield NO_CONTEXT_ANSWER
            return
        produced = False
        for chunk in self.llm.stream(build_messages(question, hits)):
            text = _text(chunk.content)
            if text:
                produced = True
                yield text
        if not produced:
            yield EMPTY_REPLY_ANSWER

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Question is empty.")
        hits = self.retrieve(question)
        return Answer(question=question, text="".join(self.stream(question, hits)), sources=hits)
