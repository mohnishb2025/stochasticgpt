"""Local log of every question, what was retrieved for it, the answer, and user feedback.

The log is a JSON Lines file (``logs/interactions.jsonl`` by default) with two kinds of record,
told apart by their ``type`` field:

- ``"interaction"``: one per question (see :class:`Interaction`).
- ``"feedback"``: a thumbs up/down and optional comment on an earlier interaction
  (see :class:`Feedback`). A user can change their mind, so several may exist per interaction;
  the last one counts.

``stochasticgpt report`` (``report.py``) reads this file and summarises what to improve.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .vectorstore import Hit

log = logging.getLogger(__name__)

OUTCOMES = ("answered", "no_context", "empty_reply", "interrupted", "error")


def new_id() -> str:
    return uuid.uuid4().hex


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def source_record(rank: int, hit: Hit) -> dict:
    """The parts of a retrieved chunk worth keeping in the log (not its full text)."""
    return {
        "rank": rank,
        "source": hit.chunk.source,
        "chapter": hit.chunk.chapter,
        "title": hit.chunk.title,
        "page": hit.chunk.page,
        "score": round(hit.score, 4),
    }


@dataclass
class Interaction:
    question: str
    interface: str  # "web" or "cli"
    session_id: str
    chat_model: str
    embedding_model: str
    thinking: str
    top_k: int
    sources: list[dict] = field(default_factory=list)  # source_record() per retrieved chunk
    answer: str = ""
    outcome: str = "answered"  # one of OUTCOMES
    error: str | None = None
    search_query: str = ""  # what was searched: the question, or its standalone rewrite
    history_turns: int = 0  # earlier turns sent with the question
    rewrite_ms: int = 0
    retrieval_ms: int = 0
    answer_ms: int = 0
    id: str = field(default_factory=new_id)
    timestamp: str = field(default_factory=utc_now)
    type: str = "interaction"


@dataclass
class Feedback:
    interaction_id: str
    rating: str | None  # "up", "down", or None when the rating was cleared
    comment: str = ""
    timestamp: str = field(default_factory=utc_now)
    type: str = "feedback"


class InteractionLog:
    """Append-only JSON Lines log. ``path=None`` disables it: writes do nothing.

    Writing never raises: a full disk or a locked file must not stop the tutor from answering,
    so failures are reported through the ``logging`` module instead.
    """

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()  # Streamlit serves each browser session on its own thread

    @property
    def enabled(self) -> bool:
        return self.path is not None

    def write(self, record: Interaction | Feedback) -> None:
        if self.path is None:
            return
        line = json.dumps(asdict(record), ensure_ascii=False) + "\n"
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
        except OSError as exc:
            log.warning("Could not write to the interaction log %s: %s", self.path, exc)

    def read(self) -> list[dict]:
        """All records, oldest first. Lines that are not valid JSON objects are skipped."""
        if self.path is None or not self.path.is_file():
            return []
        records = []
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict):
                    records.append(record)
        return records
