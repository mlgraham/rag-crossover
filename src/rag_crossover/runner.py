"""Run an experiment with a hard spending limit. Safe to stop and resume."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rag_crossover.approaches import AgentSearch, FullPrompt, Retrieval
from rag_crossover.config import Experiment
from rag_crossover.corpus import CollectionBuilder, Document, Group, Library
from rag_crossover.costs import Prices, Usage, cost
from rag_crossover.grading import grade
from rag_crossover.models import MAX_OUTPUT_TOKENS, Model
from rag_crossover.planning import expected_usage
from rag_crossover.retrieval import Embedder, HybridIndex, KeywordIndex, Reranker, VectorIndex

if TYPE_CHECKING:
    from rag_crossover.voyage import VoyageClient

logger = logging.getLogger(__name__)


class BudgetReached(RuntimeError):
    """The next question could push spending past the limit."""


class Ledger:
    """Results on disk, one JSON line each, and the money they cost."""

    def __init__(self, path: Path, limit: float) -> None:
        self.path = path
        self.limit = limit
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        self.rows = [json.loads(line) for line in lines]
        self.done = {(row["approach"], row["size"], row["question_id"]) for row in self.rows}
        self.spent = sum(row["answer_cost"] + row["grading_cost"] for row in self.rows)

    def reserve(self, worst_case: float) -> None:
        if self.spent + worst_case > self.limit:
            raise BudgetReached(f"spent ${self.spent:.2f}; the next question could pass ${self.limit:.2f}")

    def add(self, row: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.rows.append(row)
        self.done.add((row["approach"], row["size"], row["question_id"]))
        self.spent += row["answer_cost"] + row["grading_cost"]


def build_approach(
    name: str,
    model: Model,
    documents: Sequence[Document],
    local_models: Callable[[], tuple[Embedder, Reranker]],
    excerpts: int,
    voyage: Callable[[], VoyageClient] | None = None,
    vector_setup: str = "",
) -> FullPrompt | AgentSearch | Retrieval:
    if name == "full_prompt":
        return FullPrompt(model, documents)
    if name == "agent_search":
        return AgentSearch(model, documents)
    if name == "keyword_rag":
        return Retrieval(model, KeywordIndex(documents).search, excerpts)
    if name == "hybrid_rag":
        return Retrieval(model, HybridIndex(documents, *local_models()).search, excerpts)
    if name == "vector_rag":
        if voyage is None:
            raise ValueError("vector_rag needs a Voyage client")
        client = voyage()
        index = VectorIndex(documents, client, vector_setup)
        return Retrieval(model, index.search, excerpts, lambda: client.query_cost)
    raise ValueError(f"unknown approach {name}")


def worst_case(approach: str, size: int, experiment: Experiment, prices: dict[str, Prices]) -> float:
    """An upper guess for one question: a cold cache, three times the expected agent work, full output."""
    usage = expected_usage(approach, size, 0, experiment.assumptions)
    if approach == "agent_search":
        usage = usage + usage + usage
    usage = usage + Usage(output_tokens=MAX_OUTPUT_TOKENS)
    grading = Usage(experiment.assumptions.judge_input_tokens, MAX_OUTPUT_TOKENS)
    return cost(usage, prices[experiment.model]) + cost(grading, prices[experiment.judge])


def run(
    experiment: Experiment,
    library: Library,
    builder: CollectionBuilder,
    groups: Sequence[Group],
    model: Model,
    judge: Model,
    prices: dict[str, Prices],
    ledger: Ledger,
    local_models: Callable[[], tuple[Embedder, Reranker]],
    voyage: Callable[[], VoyageClient] | None = None,
) -> None:
    for size in experiment.sizes:
        for group in groups:
            documents = None
            for name in experiment.approaches:
                todo = [question for question in group.questions if (name, size, question.id) not in ledger.done]
                if not todo:
                    continue
                if documents is None:
                    documents = library.get(builder.collection(group, size))
                approach = build_approach(
                    name, model, documents, local_models, experiment.excerpts, voyage, experiment.vector_setup
                )
                for question in todo:
                    ledger.reserve(worst_case(name, size, experiment, prices))
                    answer = approach.answer(question)
                    verdict = grade(judge, question, answer.text)
                    gold = set(question.gold_ids)
                    ledger.add({
                        "experiment": experiment.name,
                        "model": experiment.model,
                        "approach": name,
                        "size": size,
                        "excerpts": experiment.excerpts if name.endswith("_rag") else None,
                        "setup": experiment.vector_setup if name == "vector_rag" else None,
                        "group": group.index,
                        "question_id": question.id,
                        "question_type": question.type,
                        "answer": answer.text,
                        "sources": answer.sources,
                        "stop_reason": answer.stop_reason,
                        "steps": answer.steps,
                        "seconds": round(answer.seconds, 2),
                        "gold_seen": len(gold & set(answer.seen_ids)) / len(gold) if gold else None,
                        "usage": asdict(answer.usage),
                        "search_cost": answer.search_cost,
                        "answer_cost": cost(answer.usage, prices[experiment.model]) + answer.search_cost,
                        "correct": verdict.correct,
                        "completeness": verdict.completeness,
                        "grader_reason": verdict.reason,
                        "grading_cost": cost(verdict.usage, prices[experiment.judge]),
                    })
                    logger.info("%s %s %s: spent $%.2f", name, size, question.id, ledger.spent)
