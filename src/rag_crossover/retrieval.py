"""Keyword, hybrid and hosted vector search, and the agent's file tools."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rag_crossover.corpus import Document, Question

if TYPE_CHECKING:
    from rag_crossover.voyage import VoyageClient

CHUNK_CHARS = 1_700
CHUNK_OVERLAP = 200
CANDIDATES = 50
SETUPS = ("vector", "vector_rerank", "hybrid_rerank")
RRF_CONSTANT = 60
WORD = re.compile(r"\w+")

Embedder = Callable[[Sequence[str]], Any]
Reranker = Callable[[str, Sequence[str]], Sequence[float]]


@dataclass(frozen=True)
class Chunk:
    document_id: str
    source: str
    text: str

    def render(self) -> str:
        return f'<excerpt id="{self.document_id}" source="{self.source}">\n{self.text}\n</excerpt>\n'


def split_document(document: Document) -> list[Chunk]:
    """Overlapping pieces, each starting with the document's title for context."""
    pieces = []
    start = 0
    while True:
        body = document.text[start : start + CHUNK_CHARS]
        text = body if start == 0 else f"{document.title}\n[...]\n{body}"
        pieces.append(Chunk(document.id, document.source, text))
        if start + CHUNK_CHARS >= len(document.text):
            return pieces
        start += CHUNK_CHARS - CHUNK_OVERLAP


class KeywordIndex:
    """BM25 over chunks, using SQLite's built-in full-text search."""

    def __init__(self, documents: Sequence[Document]) -> None:
        self.chunks = [chunk for document in documents for chunk in split_document(document)]
        self.connection = sqlite3.connect(":memory:")
        self.connection.execute("CREATE VIRTUAL TABLE chunks USING fts5(text, tokenize='porter unicode61')")
        self.connection.executemany(
            "INSERT INTO chunks(rowid, text) VALUES (?, ?)",
            ((position, chunk.text) for position, chunk in enumerate(self.chunks)),
        )

    def rank(self, query: str, limit: int) -> list[int]:
        words = dict.fromkeys(word.lower() for word in WORD.findall(query))
        if not words:
            return []
        expression = " OR ".join(f'"{word}"' for word in words)
        rows = self.connection.execute(
            "SELECT rowid FROM chunks WHERE chunks MATCH ? ORDER BY bm25(chunks), rowid LIMIT ?",
            (expression, limit),
        )
        return [row[0] for row in rows]

    def search(self, query: str, limit: int) -> list[Chunk]:
        return [self.chunks[position] for position in self.rank(query, limit)]


def merge_rankings(rankings: Sequence[Sequence[int]]) -> list[int]:
    """Reciprocal rank fusion."""
    scores: Counter[int] = Counter()
    for ranking in rankings:
        for place, position in enumerate(ranking):
            scores[position] += 1 / (RRF_CONSTANT + place + 1)
    return sorted(scores, key=lambda position: (-scores[position], position))


class HybridIndex:
    """Keyword plus vector search, merged and then reranked."""

    def __init__(self, documents: Sequence[Document], embed: Embedder, rerank: Reranker) -> None:
        self.keyword = KeywordIndex(documents)
        self.embed = embed
        self.rerank = rerank
        self.vectors = embed([chunk.text for chunk in self.keyword.chunks])

    def search(self, query: str, limit: int) -> list[Chunk]:
        similarities = self.vectors @ self.embed([query])[0]
        by_meaning = [int(position) for position in (-similarities).argsort(kind="stable")[:CANDIDATES]]
        merged = merge_rankings([self.keyword.rank(query, CANDIDATES), by_meaning])[:CANDIDATES]
        chunks = [self.keyword.chunks[position] for position in merged]
        scores = self.rerank(query, [chunk.text for chunk in chunks])
        order = sorted(range(len(chunks)), key=lambda place: -scores[place])
        return [chunks[place] for place in order[:limit]]


class VectorIndex:
    """Search with Voyage's embeddings: alone, reranked, or merged with keyword search and reranked."""

    def __init__(self, documents: Sequence[Document], client: VoyageClient, setup: str) -> None:
        if setup not in SETUPS:
            raise ValueError(f"unknown setup {setup!r}: use one of {', '.join(SETUPS)}")
        self.client = client
        self.setup = setup
        self.keyword = KeywordIndex(documents) if setup == "hybrid_rerank" else None
        self.chunks = (
            self.keyword.chunks if self.keyword else [chunk for document in documents for chunk in split_document(document)]
        )
        self.vectors = client.embed_documents([chunk.text for chunk in self.chunks])

    def search(self, query: str, limit: int) -> list[Chunk]:
        similarities = self.vectors @ self.client.embed_query(query)
        wanted = limit if self.setup == "vector" else CANDIDATES
        ranked = [int(position) for position in (-similarities).argsort(kind="stable")[:wanted]]
        if self.setup == "vector":
            return [self.chunks[position] for position in ranked]
        if self.keyword:
            ranked = merge_rankings([self.keyword.rank(query, CANDIDATES), ranked])[:CANDIDATES]
        chunks = [self.chunks[position] for position in ranked]
        scores = self.client.rerank(query, [chunk.text for chunk in chunks])
        order = sorted(range(len(chunks)), key=lambda place: -scores[place])
        return [chunks[place] for place in order[:limit]]


def gold_recall(search: Callable[[str, int], list[Chunk]], questions: Sequence[Question], limit: int) -> float:
    """Average share of a question's needed documents among its excerpts. Skips questions that need none."""
    shares = []
    for question in questions:
        if question.gold_ids:
            found = {chunk.document_id for chunk in search(question.text, limit)}
            shares.append(len(found & set(question.gold_ids)) / len(set(question.gold_ids)))
    return sum(shares) / len(shares)


def local_models() -> tuple[Embedder, Reranker]:
    """Small open models that run on this machine. Downloads them on first use."""
    import numpy
    from fastembed import TextEmbedding
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    embedding = TextEmbedding("BAAI/bge-small-en-v1.5")
    cross_encoder = TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2")

    def embed(texts: Sequence[str]) -> Any:
        vectors = numpy.array(list(embedding.embed(texts)), dtype="float32")
        return vectors / numpy.linalg.norm(vectors, axis=1, keepdims=True)

    def rerank(query: str, texts: Sequence[str]) -> Sequence[float]:
        return list(cross_encoder.rerank(query, texts))

    return embed, rerank


class FileTools:
    """Read-only search tools over one collection. The agent never gets a shell."""

    MATCH_LIMIT = 30
    LINE_CHARS = 300
    READ_CHARS = 12_000

    DEFINITIONS: list[dict[str, Any]] = [
        {
            "name": "search",
            "description": (
                "Search every document for a case-insensitive regular expression, line by line. Returns matching "
                "lines with document IDs, at most 30, spread across documents. Try several wordings."
            ),
            "input_schema": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
                "additionalProperties": False,
            },
            "strict": True,
        },
        {
            "name": "read",
            "description": "Read one document by ID, up to 12,000 characters from the given offset.",
            "input_schema": {
                "type": "object",
                "properties": {"document_id": {"type": "string"}, "offset": {"type": "integer"}},
                "required": ["document_id", "offset"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    ]

    def __init__(self, documents: Sequence[Document]) -> None:
        self.documents = {document.id: document for document in documents}

    def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Return the result text and whether it is an error."""
        if name == "search":
            return self._search(str(arguments.get("pattern", "")))
        if name == "read":
            return self._read(str(arguments.get("document_id", "")), int(arguments.get("offset", 0)))
        return f"unknown tool {name}", True

    def _search(self, pattern: str) -> tuple[str, bool]:
        try:
            expression = re.compile(pattern, re.IGNORECASE)
        except re.error as error:
            return f"invalid pattern: {error}", True
        # Skip documents with no match anywhere before splitting the rest into lines. \A and \Z mean
        # something different in a whole document, so they take the slow path.
        whole = None if re.search(r"\\[AZ]", pattern) else re.compile(pattern, re.IGNORECASE | re.MULTILINE)
        matches: list[list[str]] = []
        for document in self.documents.values():
            if whole and not whole.search(document.text):
                continue
            lines = [line for line in document.text.splitlines() if expression.search(line)]
            if lines:
                matches.append([f"{document.id} ({document.title}): {line[: self.LINE_CHARS]}" for line in lines])
        if not matches:
            return "no matches", False
        shown: list[str] = []
        depth = 0
        while len(shown) < self.MATCH_LIMIT and any(depth < len(lines) for lines in matches):
            shown.extend(lines[depth] for lines in matches if depth < len(lines))
            depth += 1
        total = sum(len(lines) for lines in matches)
        shown = shown[: self.MATCH_LIMIT]
        header = f"{total} matching lines in {len(matches)} documents"
        if total > len(shown):
            header += f"; showing {len(shown)}, so narrow the pattern to see others"
        return "\n".join([header, *shown]), False

    def _read(self, document_id: str, offset: int) -> tuple[str, bool]:
        document = self.documents.get(document_id)
        if document is None:
            return f"no document {document_id}", True
        offset = max(offset, 0)
        text = document.text[offset : offset + self.READ_CHARS]
        left = len(document.text) - offset - len(text)
        return text + (f"\n[{left} more characters]" if left > 0 else ""), False
