"""Synthetic documents and a scripted model, so tests never use the network."""

from __future__ import annotations

from typing import Any

from rag_crossover.corpus import Document, Question
from rag_crossover.costs import Usage
from rag_crossover.models import Reply


def document_id(number: int) -> str:
    return f"dsid_{number:032x}"


def make_document(number: int, body: str = "filler", length: int = 400) -> Document:
    text = f"Title {number}\n{body}\n"
    return Document(document_id(number), "jira", text + "x" * max(0, length - len(text)))


def make_question(number: int, gold: tuple[int, ...] = (), kind: str = "basic") -> Question:
    return Question(
        f"q{number}", kind, f"What is fact {number}?", tuple(map(document_id, gold)), f"Fact {number}.", ("one", "two")
    )


class ScriptedModel:
    """Returns prepared replies in order, repeating the last, and records every request."""

    def __init__(self, *replies: Reply) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def send(self, system: str, messages: list[dict[str, Any]], **options: Any) -> Reply:
        self.requests.append({"system": system, "messages": list(messages), **options})
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def text_reply(text: str, usage: Usage = Usage(100, 10), stop_reason: str = "end_turn") -> Reply:
    return Reply(text, usage, stop_reason)
