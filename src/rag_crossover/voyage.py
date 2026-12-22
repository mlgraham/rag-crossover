"""Hosted embeddings and reranking from Voyage AI, with saved vectors and a hard token limit."""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx2

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "voyage-4-large"
RERANKING_MODEL = "rerank-3"
# US dollars per million tokens, from https://docs.voyageai.com/docs/pricing on 2026-12-21.
LIST_PRICES = {EMBEDDING_MODEL: 0.12, RERANKING_MODEL: 0.05}
MILLION = 1_000_000
# One request takes up to 1,000 texts and 120,000 tokens. Documents run at 2.46 characters per token.
BATCH_TEXTS = 1_000
BATCH_CHARS = 200_000
CHARS_PER_TOKEN = 2.0
ATTEMPTS = 8


class TokenLimit(RuntimeError):
    """The next request could pass the token limit."""


class VoyageClient:
    """Document vectors are saved on disk, so each text is embedded once however often a run restarts."""

    def __init__(
        self, key: str, path: Path, limit: int, transport: httpx2.BaseTransport | None = None, pause: float = 2.0
    ) -> None:
        self.limit = limit
        self.pause = pause
        # List price of the work done for questions. Embedding the documents is left out, like all index building.
        self.query_cost = 0.0
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB)")
        self.connection.execute("CREATE TABLE IF NOT EXISTS used (model TEXT PRIMARY KEY, tokens INTEGER)")
        self.http = httpx2.Client(
            base_url="https://api.voyageai.com/v1", headers={"Authorization": f"Bearer {key}"},
            timeout=120, transport=transport,
        )

    def tokens_used(self) -> int:
        return self.connection.execute("SELECT coalesce(sum(tokens), 0) FROM used").fetchone()[0]

    def _post(self, path: str, body: dict[str, Any], chars: int) -> dict[str, Any]:
        if self.tokens_used() + chars / CHARS_PER_TOKEN > self.limit:
            raise TokenLimit(f"used {self.tokens_used():,} Voyage tokens; the next request could pass {self.limit:,}")
        for attempt in range(1, ATTEMPTS + 1):
            try:
                response = self.http.post(path, json=body)
            except httpx2.TransportError:
                if attempt == ATTEMPTS:
                    raise
            else:
                busy = response.status_code == 429 or response.status_code >= 500
                if not busy or attempt == ATTEMPTS:
                    break
            time.sleep(self.pause * 2 ** (attempt - 1))
        response.raise_for_status()
        reply = response.json()
        with self.connection:
            self.connection.execute(
                "INSERT INTO used VALUES (?, ?) ON CONFLICT (model) DO UPDATE SET tokens = tokens + excluded.tokens",
                (body["model"], reply["usage"]["total_tokens"]),
            )
        return reply

    def _embed(self, texts: Sequence[str], kind: str) -> tuple[Any, int]:
        import numpy

        body = {"input": list(texts), "model": EMBEDDING_MODEL, "input_type": kind, "encoding_format": "base64"}
        reply = self._post("/embeddings", body, sum(map(len, texts)))
        rows = sorted(reply["data"], key=lambda row: row["index"])
        vectors = numpy.stack([numpy.frombuffer(base64.b64decode(row["embedding"]), dtype="<f4") for row in rows])
        if len(vectors) != len(texts):
            raise RuntimeError(f"sent {len(texts)} texts, got {len(vectors)} vectors")
        return vectors / numpy.linalg.norm(vectors, axis=1, keepdims=True), reply["usage"]["total_tokens"]

    def embed_documents(self, texts: Sequence[str]) -> Any:
        """One vector per text, in order. Only texts without a saved vector are sent."""
        import numpy

        keys = [hashlib.sha256(f"{EMBEDDING_MODEL}\n{text}".encode()).hexdigest() for text in texts]
        saved = {key for (key,) in self.connection.execute("SELECT key FROM vectors")}
        missing = {key: text for key, text in zip(keys, texts, strict=True) if key not in saved}
        batch: list[str] = []
        done = 0
        waiting = list(missing.items())
        for place, (key, text) in enumerate(waiting):
            batch.append(key)
            following = len(waiting[place + 1][1]) if place + 1 < len(waiting) else BATCH_CHARS
            if len(batch) == BATCH_TEXTS or sum(len(missing[name]) for name in batch) + following > BATCH_CHARS:
                vectors, _ = self._embed([missing[name] for name in batch], "document")
                with self.connection:
                    self.connection.executemany(
                        "INSERT INTO vectors VALUES (?, ?)",
                        [(name, vector.tobytes()) for name, vector in zip(batch, vectors, strict=True)],
                    )
                done += len(batch)
                logger.info("embedded %s of %s new texts, %s tokens in all", done, len(waiting), self.tokens_used())
                batch = []
        found = []
        for key in keys:
            (blob,) = self.connection.execute("SELECT vector FROM vectors WHERE key = ?", (key,)).fetchone()
            found.append(numpy.frombuffer(blob, dtype="<f4"))
        return numpy.stack(found)

    def embed_query(self, text: str) -> Any:
        vectors, tokens = self._embed([text], "query")
        self.query_cost += tokens * LIST_PRICES[EMBEDDING_MODEL] / MILLION
        return vectors[0]

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        """A relevance score for each text, in the order given."""
        body = {"query": query, "documents": list(texts), "model": RERANKING_MODEL}
        reply = self._post("/rerank", body, len(query) * len(texts) + sum(map(len, texts)))
        self.query_cost += reply["usage"]["total_tokens"] * LIST_PRICES[RERANKING_MODEL] / MILLION
        scores = {row["index"]: row["relevance_score"] for row in reply["data"]}
        return [scores[place] for place in range(len(texts))]


def connect(root: Path, limit: int) -> VoyageClient:
    """Uses VOYAGE_API_KEY from the environment, or from the untracked .env file."""
    key = os.environ.get("VOYAGE_API_KEY", "")
    settings = root / ".env"
    if not key and settings.exists():
        for line in settings.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "VOYAGE_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise SystemExit("Set VOYAGE_API_KEY, or put VOYAGE_API_KEY=... in .env")
    return VoyageClient(key, root / "data" / "voyage.sqlite", limit)
