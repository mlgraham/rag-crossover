"""Index the benchmark's documents and build nested collections of a chosen token size."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import sqlite3
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

logger = logging.getLogger(__name__)

DOCUMENT_NAME = re.compile(r"(?P<id>dsid_[0-9a-f]{32})__(?P<slug>.+)\.txt$")
# High-level questions describe the whole company, so their answer changes with collection size.
EXCLUDED_TYPES = frozenset({"high_level"})


@dataclass(frozen=True)
class Document:
    id: str
    source: str
    text: str

    @property
    def title(self) -> str:
        return self.text.split("\n", 1)[0].strip()

    def render(self) -> str:
        return f'<document id="{self.id}" source="{self.source}">\n{self.text}\n</document>\n'


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    text: str
    gold_ids: tuple[str, ...]
    answer: str
    facts: tuple[str, ...]


@dataclass(frozen=True)
class Group:
    """Questions that share one set of collections."""

    index: int
    questions: tuple[Question, ...]

    @property
    def gold_ids(self) -> frozenset[str]:
        return frozenset(gold for question in self.questions for gold in question.gold_ids)


def load_questions(path: Path) -> list[Question]:
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        questions.append(Question(
            row["question_id"], row["question_type"], row["question"],
            tuple(row["expected_doc_ids"]), row["gold_answer"], tuple(row["answer_facts"]),
        ))
    return questions


def stable_fraction(seed: int, key: str) -> float:
    """A repeatable pseudo-random number in [0, 1) for `key`."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def split_of(question: Question, seed: int) -> str:
    """20% of questions are for tuning prompts and settings. Results never use them."""
    return "dev" if stable_fraction(seed, f"split:{question.id}") < 0.2 else "test"


def sample_questions(questions: Iterable[Question], split: str, count: int, seed: int) -> list[Question]:
    """Pick `count` questions from one split, keeping the mix of question types."""
    pool: dict[str, list[Question]] = defaultdict(list)
    for question in questions:
        if question.type not in EXCLUDED_TYPES and split_of(question, seed) == split:
            pool[question.type].append(question)
    total = sum(len(members) for members in pool.values())
    if count > total:
        raise ValueError(f"asked for {count} questions but the {split} split has {total}")
    shares = {kind: count * len(members) / total for kind, members in pool.items()}
    quotas = {kind: int(share) for kind, share in shares.items()}
    by_remainder = sorted(pool, key=lambda kind: (quotas[kind] - shares[kind], kind))
    for kind in by_remainder[: count - sum(quotas.values())]:
        quotas[kind] += 1
    chosen = []
    for kind, members in sorted(pool.items()):
        members.sort(key=lambda question: stable_fraction(seed, question.id))
        chosen.extend(members[: quotas[kind]])
    return sorted(chosen, key=lambda question: stable_fraction(seed, f"order:{question.id}"))


class Library:
    """All documents, in a SQLite file."""

    def __init__(self, path: Path) -> None:
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, source TEXT, text TEXT, chars INTEGER)"
        )

    def add(self, documents: Iterable[Document]) -> None:
        with self.connection:
            self.connection.executemany(
                "INSERT OR REPLACE INTO documents VALUES (?, ?, ?, ?)",
                ((document.id, document.source, document.text, len(document.text)) for document in documents),
            )

    def sizes(self) -> dict[str, int]:
        return dict(self.connection.execute("SELECT id, chars FROM documents"))

    def get(self, document_ids: Iterable[str]) -> list[Document]:
        documents = []
        for document_id in document_ids:
            row = self.connection.execute(
                "SELECT id, source, text FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"{document_id} is not in the index")
            documents.append(Document(*row))
        return documents


def read_archive(path: Path) -> Iterator[Document]:
    """Read documents straight from a benchmark zip without extracting it."""
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            match = DOCUMENT_NAME.search(name)
            if match:
                parts = [part for part in PurePosixPath(name).parts if part != "sources"]
                yield Document(match["id"], parts[0], archive.read(name).decode("utf-8"))


class CollectionBuilder:
    """Choose which documents go in each collection.

    For one group of questions the collections are nested: a larger one contains every document of
    a smaller one, so size is the only thing that changes. Gold documents are always included.
    """

    def __init__(self, sizes: dict[str, int], chars_per_token: float, seed: int) -> None:
        self.sizes = sizes
        self.chars_per_token = chars_per_token
        self.seed = seed
        self.filler = sorted(sizes, key=lambda document_id: stable_fraction(seed, f"filler:{document_id}"))

    def tokens(self, document_ids: Iterable[str]) -> int:
        return round(sum(self.sizes[document_id] for document_id in document_ids) / self.chars_per_token)

    def group(self, questions: Iterable[Question], gold_budget: int) -> list[Group]:
        """First-fit: each group's gold documents stay within `gold_budget` tokens."""
        bins: list[tuple[list[Question], set[str]]] = []
        for question in questions:
            missing = [gold for gold in question.gold_ids if gold not in self.sizes]
            if missing:
                raise KeyError(f"{question.id} needs documents that are not indexed: {missing[:3]}")
            if self.tokens(question.gold_ids) > gold_budget:
                raise ValueError(f"{question.id} alone needs more than {gold_budget} tokens of documents")
            for members, gold in bins:
                if self.tokens(gold.union(question.gold_ids)) <= gold_budget:
                    members.append(question)
                    gold.update(question.gold_ids)
                    break
            else:
                bins.append(([question], set(question.gold_ids)))
        return [Group(index, tuple(members)) for index, (members, _) in enumerate(bins)]

    def collection(self, group: Group, token_size: int) -> list[str]:
        """Document IDs for one collection, in an order that hides where the gold ones are."""
        chosen = set(group.gold_ids)
        budget = token_size * self.chars_per_token - sum(self.sizes[gold] for gold in chosen)
        for document_id in self.filler:
            if document_id in chosen:
                continue
            budget -= self.sizes[document_id]
            if budget < 0:
                break
            chosen.add(document_id)
        else:
            raise ValueError(f"not enough documents to fill {token_size:,} tokens")
        ordered = sorted(chosen)
        random.Random(f"{self.seed}:{group.index}:{token_size}").shuffle(ordered)
        return ordered
