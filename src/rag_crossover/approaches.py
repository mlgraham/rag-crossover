"""The ways to answer a question. All share one instruction and one answer format."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from rag_crossover.corpus import Document, Question
from rag_crossover.costs import Usage
from rag_crossover.models import Model, Reply
from rag_crossover.retrieval import Chunk, FileTools

MAX_AGENT_STEPS = 20
SOURCE_ID = re.compile(r"dsid_[0-9a-f]{32}")

INSTRUCTIONS = """You answer questions about a company using only its internal documents.
Include every detail the question asks for, and keep the answer short.
If documents disagree, say so and explain which to trust.
If the documents do not contain the answer, say that plainly and do not guess.
End with one line: "Sources:" followed by the IDs of the documents you relied on, or "Sources: none"."""


@dataclass(frozen=True)
class Answer:
    text: str
    sources: tuple[str, ...]
    usage: Usage
    seconds: float
    steps: int
    stop_reason: str
    # Documents the model had in front of it, for telling search misses from reasoning misses.
    seen_ids: tuple[str, ...]
    # Dollars paid to a search service for this question.
    search_cost: float = 0.0


def finish(reply: Reply, usage: Usage, started: float, steps: int, seen_ids: Sequence[str]) -> Answer:
    body, marker, tail = reply.text.rpartition("Sources:")
    return Answer(
        text=(body if marker else reply.text).strip(),
        sources=tuple(dict.fromkeys(SOURCE_ID.findall(tail))) if marker else (),
        usage=usage,
        seconds=time.monotonic() - started,
        steps=steps,
        stop_reason=reply.stop_reason,
        seen_ids=tuple(dict.fromkeys(seen_ids)),
    )


class FullPrompt:
    """Every document goes in the prompt. The question comes last, so the rest can be cached."""

    def __init__(self, model: Model, documents: Sequence[Document]) -> None:
        self.model = model
        self.document_ids = [document.id for document in documents]
        self.system = f"{INSTRUCTIONS}\n\n" + "".join(document.render() for document in documents)

    def answer(self, question: Question) -> Answer:
        started = time.monotonic()
        reply = self.model.send(self.system, [{"role": "user", "content": question.text}])
        return finish(reply, reply.usage, started, 1, self.document_ids)


class Retrieval:
    """Search once, then answer from the excerpts found."""

    def __init__(
        self,
        model: Model,
        search: Callable[[str, int], list[Chunk]],
        excerpts: int,
        fees: Callable[[], float] = lambda: 0.0,
    ) -> None:
        self.model = model
        self.search = search
        self.excerpts = excerpts
        # Running total charged by the search service, if there is one.
        self.fees = fees

    def answer(self, question: Question) -> Answer:
        started = time.monotonic()
        before = self.fees()
        chunks = self.search(question.text, self.excerpts)
        search_cost = self.fees() - before
        excerpts = "".join(chunk.render() for chunk in chunks)
        reply = self.model.send(
            INSTRUCTIONS, [{"role": "user", "content": f"{excerpts}\nQuestion: {question.text}"}]
        )
        answer = finish(reply, reply.usage, started, 1, [chunk.document_id for chunk in chunks])
        return replace(answer, search_cost=search_cost)


class AgentSearch:
    """The model searches and reads files until it can answer."""

    def __init__(self, model: Model, documents: Sequence[Document]) -> None:
        self.model = model
        self.tools = FileTools(documents)
        sources = ", ".join(sorted({document.source for document in documents}))
        self.system = (
            f"{INSTRUCTIONS}\n\nUse the search and read tools to find the documents you need. "
            f"There are {len(documents):,} documents, from: {sources}."
        )

    def answer(self, question: Question) -> Answer:
        started = time.monotonic()
        messages: list[dict] = [{"role": "user", "content": question.text}]
        usage = Usage()
        seen: list[str] = []
        for step in range(1, MAX_AGENT_STEPS + 1):
            last = step == MAX_AGENT_STEPS
            reply = self.model.send(self.system, messages, tools=FileTools.DEFINITIONS, allow_tools=not last)
            usage += reply.usage
            if reply.stop_reason != "tool_use":
                break
            results = []
            for call in reply.tool_calls:
                text, failed = self.tools.call(call.name, call.arguments)
                seen.extend(SOURCE_ID.findall(text))
                if call.name == "read" and not failed:
                    seen.append(str(call.arguments["document_id"]))
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": text, "is_error": failed})
            messages.append({"role": "assistant", "content": reply.raw_content})
            messages.append({"role": "user", "content": results})
        return finish(reply, usage, started, step, seen)
