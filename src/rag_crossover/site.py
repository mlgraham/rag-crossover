"""Turn raw results into the tables and JSON behind the findings page."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from typing import Any

from rag_crossover.costs import Prices
from rag_crossover.regrade import key_of

Row = dict[str, Any]
Z_95 = 1.96
PAIRS = {
    "agent_vs_keyword": ("agent_search", "keyword_rag"),
    "vector_vs_agent": ("vector_rag", "agent_search"),
    "vector_vs_keyword": ("vector_rag", "keyword_rag"),
}
ANSWER_FIELDS = (
    "approach", "size", "question_id", "question_type", "correct", "second_grade", "completeness",
    "answer_cost_usd", "seconds", "steps", "input_tokens", "cache_write_tokens", "cache_read_tokens",
    "output_tokens", "needed_documents_seen", "stop_reason",
)


def wilson(successes: int, total: int) -> tuple[float, float]:
    """95% range for a share, which behaves near 0% and 100%."""
    share = successes / total
    spread = Z_95 * math.sqrt(share * (1 - share) / total + Z_95**2 / (4 * total**2))
    center = share + Z_95**2 / (2 * total)
    scale = 1 + Z_95**2 / total
    return (center - spread) / scale, (center + spread) / scale


def sign_test(first_only: int, second_only: int) -> float:
    """Two-sided exact test: how often a fair coin splits the disagreements at least this unevenly."""
    total = first_only + second_only
    tail = sum(math.comb(total, count) for count in range(min(first_only, second_only) + 1)) / 2**total
    return min(1.0, 2 * tail)


def cells(rows: Sequence[Row], second: dict[tuple[str, int, str], Row]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str], list[Row]] = defaultdict(list)
    for row in rows:
        grouped[row["size"], row["approach"]].append(row)
    summary = []
    for (size, approach), answers in sorted(grouped.items()):
        correct = sum(row["correct"] for row in answers)
        low, high = wilson(correct, len(answers))
        regraded = sum(second.get(key_of(row), row)["correct"] for row in answers)
        summary.append({
            "size": size, "approach": approach, "questions": len(answers), "correct": correct,
            "accuracy": correct / len(answers), "accuracy_low": low, "accuracy_high": high,
            "correct_second_grader": regraded,
            "cost_usd": mean(row["answer_cost"] for row in answers),
            "median_seconds": median(row["seconds"] for row in answers),
            "mean_output_tokens": mean(row["usage"]["output_tokens"] for row in answers),
        })
    return summary


def head_to_head(rows: Sequence[Row], size: int, first: str, second: str) -> dict[str, Any]:
    scores: dict[str, dict[str, bool]] = defaultdict(dict)
    for row in rows:
        if row["size"] == size:
            scores[row["approach"]][row["question_id"]] = row["correct"]
    shared = set(scores[first]) & set(scores[second])
    first_only = sum(scores[first][name] and not scores[second][name] for name in shared)
    second_only = sum(scores[second][name] and not scores[first][name] for name in shared)
    return {
        "size": size, "questions": len(shared), f"{first}_only": first_only, f"{second}_only": second_only,
        "p_value": sign_test(first_only, second_only),
    }


def comparisons(rows: Sequence[Row], sizes: Sequence[int], suffix: str = "") -> dict[str, list[dict[str, Any]]]:
    """Every pair of approaches, at each size where both were tested."""
    tested = {(row["size"], row["approach"]) for row in rows}
    return {
        name + suffix: [
            head_to_head(rows, size, first, second)
            for size in sizes if (size, first) in tested and (size, second) in tested
        ]
        for name, (first, second) in PAIRS.items()
    }


def write_csv(path: Path, fields: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def export(rows: Sequence[Row], grades: Sequence[Row], prices: Prices, folder: Path) -> dict[str, Any]:
    """Write data.json, summary.csv and answers.csv. Returns what went in data.json."""
    folder.mkdir(parents=True, exist_ok=True)
    second = {key_of(saved): saved for saved in grades}
    summary = cells(rows, second)
    sizes = sorted({row["size"] for row in rows})
    replaced = [{**row, "correct": second.get(key_of(row), row)["correct"]} for row in rows]
    data = {
        "cells": summary,
        "prices": asdict(prices),
        **comparisons(rows, sizes),
        **comparisons(replaced, [size for size in sizes if any(saved["size"] == size for saved in grades)], "_second_grader"),
    }
    (folder / "data.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    write_csv(folder / "summary.csv", list(summary[0]), summary)
    write_csv(folder / "answers.csv", ANSWER_FIELDS, [
        {
            "approach": row["approach"], "size": row["size"], "question_id": row["question_id"],
            "question_type": row["question_type"], "correct": row["correct"],
            "second_grade": second[key_of(row)]["correct"] if key_of(row) in second else "",
            "completeness": round(row["completeness"], 3), "answer_cost_usd": round(row["answer_cost"], 6),
            "seconds": row["seconds"], "steps": row["steps"], **row["usage"],
            "needed_documents_seen": row["gold_seen"], "stop_reason": row["stop_reason"],
        }
        for row in sorted(rows, key=key_of)
    ])
    return data
