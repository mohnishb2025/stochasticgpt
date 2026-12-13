"""The retrieval-augmented tutor: retrieve course excerpts, then ask the chat model to explain."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from .ingest import SourceFile, document_order
from .vectorstore import Hit, VectorStore

SYSTEM_PROMPT = """\
You are StochasticGPT, a patient tutor for IND ENG 173: Introduction to Stochastic Processes \
at UC Berkeley.

Rules:
- Answer using only the course excerpts provided in the user's message. If they do not contain \
what is needed, say so plainly instead of guessing.
- If the question is not about this course (for example general knowledge, programming, or \
another subject), do not answer it from your own knowledge, even if you know the answer. Say \
that it is outside the course material, and name a related course topic if there is one.
- Explain step by step, the way a strong classmate would explain it to a college student \
taking the course: define the terms you use, show each step of any derivation, and finish with \
a one-line summary.
- Write math in LaTeX: $...$ inline and $$...$$ for display equations.
- Each excerpt starts with its number in square brackets, then its chapter and PDF page. Cite \
every statement or formula you take from an excerpt by putting its number in square brackets \
right after it, for example "L = \\lambda_a W [1]". Every answer that uses the excerpts must \
contain at least one citation, however short the answer. Cite by number only, and never cite \
a number that does not appear in the excerpts. Do not list the excerpts or repeat their \
labels: the app shows the sources under your answer.
- The excerpts are only the passages retrieved for this question, not the whole course. When \
asked which chapters or topics are available, answer from the list of course material below.
- Earlier messages, if any, are the conversation so far. Use them to understand follow-up \
questions, but take course facts only from the excerpts in the latest message.
"""

REWRITE_PROMPT = """\
You rewrite a student's latest message into a standalone search query for a stochastic \
processes textbook, using the conversation for context.

Rules:
- Replace words that point back to the conversation ("this", "that", "it", "this chapter", "the \
last one") with the topic or chapter they refer to. Usually that is the topic of the most recent \
exchange.
- Keep what the student asked for, for example "explain like I am five" or "give an example".
- Do not answer the question and do not describe the conversation.
- Output only the rewritten query, wrapped in <query></query>.

Examples:

Conversation:
Student: go into detail of chapter 3
Tutor: Chapter 3 covers conditional probability and conditional expectation ...
Latest message: explain this process to me like I am five
Output: <query>Explain conditional probability and conditional expectation (chapter 3) like I \
am five</query>

Conversation:
Student: what is the last chapter?
Tutor: Chapter 11: Simulation
Latest message: what are different aspects of this chapter?
Output: <query>What are the different topics of chapter 11, Simulation?</query>

Conversation:
Student: what are Markov chains?
Tutor: A Markov chain is a stochastic process ...
Latest message: and what about it in continuous time?
Output: <query>What are continuous-time Markov chains?</query>

Conversation:
Student: what is in chapter 8?
Tutor: Chapter 8 covers queueing theory ...
Latest message: what is that last chapter you have for the textbook?
Output: <query>What is the last chapter of the textbook?</query>
"""

# Words that point back to earlier messages. Questions without any (and longer than a few words)
# are searched as typed: rewriting them can only make things worse, as seen when a standalone
# "go into detail of chapter 3" was rewritten into the previous question about chapter 11.
_REFERS_BACK = re.compile(
    r"\b(this|that|these|those|it|its|they|them|their|he|she|above|previous|earlier|last|"
    r"again|more|same|also|another|else|other|former|latter)\b",
    re.IGNORECASE,
)
_SHORT_QUESTION_WORDS = 4
# Swapped-letter typos of the longer reference words ("thsi", "taht") count too: one of the real
# logged follow-ups was "what are differentr aspects of thsi chapter?".
_REFERS_BACK_LETTERS = {
    "".join(sorted(word))
    for word in [
        "this",
        "that",
        "these",
        "those",
        "their",
        "above",
        "previous",
        "earlier",
        "last",
        "again",
        "more",
        "same",
        "also",
        "another",
        "else",
        "other",
        "former",
        "latter",
    ]
}


def needs_rewrite(question: str) -> bool:
    """True when a question probably depends on the conversation."""
    words = re.findall(r"[\w']+", question.lower())
    if len(words) <= _SHORT_QUESTION_WORDS or _REFERS_BACK.search(question):
        return True
    return any(len(w) >= 4 and "".join(sorted(w)) in _REFERS_BACK_LETTERS for w in words)


# Best-excerpt similarity below which the excerpts probably do not cover the question. Measured
# with nvidia/nemotron-3.5-embed-1b on the course textbook: off-syllabus eval questions scored
# 0.12-0.25, in-scope ones 0.23 and up (0.28 and up for topic questions). Below this value the
# model is told that the excerpts match weakly (see build_messages); the report and the eval use
# the same value to flag weak retrieval.
WEAK_MATCH_SCORE = 0.25

WEAK_MATCH_NOTE = (
    "Note: these excerpts match the question only weakly (best similarity {score:.2f}). If they "
    "do not answer it, say that the question is outside the course material instead of answering "
    "from general knowledge."
)

HISTORY_ANSWER_CHARS = 1500  # of each earlier answer sent with a follow-up question
REWRITE_ANSWER_CHARS = 600  # of each earlier answer shown to the rewriter
MAX_REWRITE_CHARS = 300  # a longer "rewrite" is treated as a failed rewrite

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
    file names, and the number maps back to the exact chapter and page shown under the answer.
    """
    where = hit.chunk.heading or hit.chunk.source
    return f"[{number}] {where}, PDF page {hit.chunk.page}"


# "chapter 8", "Ch. 4", "ch8", "chapters 4 and 6", "chapters 2, 3 or 5"
_CHAPTER_MENTION = re.compile(
    r"\b(?:chapters?|ch\.?)\s*(\d{1,2}(?:\s*(?:,|&|and|or)\s*\d{1,2})*)\b", re.IGNORECASE
)


def mentioned_chapters(question: str, available: set[int]) -> set[int]:
    """Chapter numbers the question names that exist in the index."""
    numbers = {
        int(n) for group in _CHAPTER_MENTION.findall(question) for n in re.findall(r"\d+", group)
    }
    return numbers & available


def contents_list(documents: list[SourceFile]) -> str:
    """One line per indexed document, chapters in order, then anything without a number."""
    return "\n".join(f"- {d.heading or d.file}" for d in sorted(documents, key=document_order))


@dataclass(frozen=True)
class Turn:
    """One earlier exchange of the conversation."""

    question: str
    answer: str


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + " ..."


def build_messages(
    question: str,
    hits: list[Hit],
    contents: str = "",
    history: list[Turn] | None = None,
) -> list[BaseMessage]:
    """System rules (+ contents list), earlier turns, then the excerpts and the question.

    A follow-up's search rewrite is not shown here: the model reads the earlier turns itself,
    so a wrong rewrite can only affect which excerpts were found, not how the question is read.
    """
    system = SYSTEM_PROMPT
    if contents:
        system += f"\nCourse material in the index:\n{contents}\n"
    messages: list[BaseMessage] = [SystemMessage(content=system)]
    for turn in history or []:
        messages.append(HumanMessage(content=turn.question))
        messages.append(AIMessage(content=_truncate(turn.answer, HISTORY_ANSWER_CHARS)))
    excerpts = "\n\n".join(
        f"{source_label(n, h)}\n{h.chunk.text}" for n, h in enumerate(hits, start=1)
    )
    user = f"Course excerpts:\n<excerpts>\n{excerpts}\n</excerpts>\n\nQuestion: {question}"
    best = max((h.score for h in hits), default=None)
    if best is not None and best < WEAK_MATCH_SCORE:
        user += "\n\n" + WEAK_MATCH_NOTE.format(score=best)
    messages.append(HumanMessage(content=user))
    return messages


def rewrite_messages(question: str, history: list[Turn]) -> list[BaseMessage]:
    conversation = "\n".join(
        f"Student: {t.question}\n"
        f"Tutor: {_truncate(' '.join(t.answer.split()), REWRITE_ANSWER_CHARS)}"
        for t in history
    )
    return [
        SystemMessage(content=REWRITE_PROMPT),
        HumanMessage(content=f"Conversation:\n{conversation}\nLatest message: {question}"),
    ]


_QUERY_TAG = re.compile(r"<query>(.*?)</query>", re.IGNORECASE | re.DOTALL)


def _normalise_text(text: str) -> str:
    return " ".join(re.findall(r"[\w']+", text.lower()))


def _clean_rewrite(reply: str, question: str, history: list[Turn] | None = None) -> str:
    """The query inside <query> tags, or the original question when the reply is unusable.

    Rejected: no tags (the model answered or explained instead), an empty or overly long query,
    and a query that just repeats an earlier question of the conversation.
    """
    match = _QUERY_TAG.search(reply)
    if not match:
        return question
    text = " ".join(match.group(1).split()).strip("\"'“”` ")
    if not 0 < len(text) <= MAX_REWRITE_CHARS:
        return question
    earlier = {_normalise_text(t.question) for t in history or []}
    if _normalise_text(text) in earlier - {_normalise_text(question)}:
        return question
    return text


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
    search_query: str = ""  # what was searched: the question, or its standalone rewrite


class Tutor:
    def __init__(
        self,
        store: VectorStore,
        embeddings: Embeddings,
        llm: BaseChatModel,
        top_k: int = 4,
        history_turns: int = 0,
    ) -> None:
        self.store = store
        self.embeddings = embeddings
        self.llm = llm
        self.top_k = top_k
        self.history_turns = history_turns
        self.contents = contents_list(store.manifest.documents) if store is not None else ""

    def recent(self, history: list[Turn] | None) -> list[Turn]:
        """The last ``history_turns`` turns of ``history`` (none when history is off)."""
        if not history or self.history_turns <= 0:
            return []
        return list(history[-self.history_turns :])

    def rewrite(self, question: str, history: list[Turn] | None = None) -> str:
        """A standalone version of a follow-up question, for searching.

        Search only sees the words of the question, so "explain this process" after a question
        about chapter 3 finds nothing useful. One extra model call rewrites it using the recent
        conversation. Without history, or when the question does not point back to it
        (:func:`needs_rewrite`), the question is returned unchanged and no call is made.
        """
        recent = self.recent(history)
        if not recent or not needs_rewrite(question):
            return question
        reply = self.llm.invoke(rewrite_messages(question, recent))
        return _clean_rewrite(_text(reply.content), question, recent)

    def retrieve(self, question: str, search_query: str | None = None) -> list[Hit]:
        """The ``top_k`` chunks closest to ``search_query`` (default: the question).

        Chapters the user named in the question ("explain chapter 8") limit the search to those
        chapters, because a chapter number alone carries too little meaning for the embedding to
        find the right pages reliably. Chapters that appear only in a rewrite do not filter: a
        wrong rewrite must not be able to lock the search into the wrong chapter.
        """
        query = search_query or question
        chapters = mentioned_chapters(question, self.store.chapters)
        return self.store.search(query, self.embeddings, self.top_k, chapters or None)

    def stream(
        self,
        question: str,
        hits: list[Hit],
        history: list[Turn] | None = None,
    ) -> Iterator[str]:
        """Yield the answer text as the model generates it."""
        if not hits:
            yield NO_CONTEXT_ANSWER
            return
        produced = False
        messages = build_messages(question, hits, self.contents, self.recent(history))
        for chunk in self.llm.stream(messages):
            text = _text(chunk.content)
            if text:
                produced = True
                yield text
        if not produced:
            yield EMPTY_REPLY_ANSWER

    def ask(self, question: str, history: list[Turn] | None = None) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Question is empty.")
        search_query = self.rewrite(question, history)
        hits = self.retrieve(question, search_query)
        text = "".join(self.stream(question, hits, history))
        return Answer(question=question, text=text, sources=hits, search_query=search_query)
