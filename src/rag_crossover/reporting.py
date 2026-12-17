"""Summarize results and apply the decision rule from PROTOCOL.md."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean, median
from typing import Any

from rag_crossover.costs import MILLION, Prices, full_prompt_input_cost

RESAMPLES = 4_000
TOLERANCE = 0.03


@dataclass(frozen=True)
class Summary:
    approach: str
    size: int
    questions: int
    accuracy: float
    completeness: float
    median_seconds: float
    gap_low: float
    gap_high: float
    cost_by_traffic: dict[float, float]

    @property
    def verdict(self) -> str:
        """Compared with the most accurate approach at this size."""
        if self.gap_low >= -TOLERANCE:
            return "close enough"
        if self.gap_high < -TOLERANCE:
            return "worse"
        return "unclear"


def paired_gap(scores: Sequence[float], best: Sequence[float], seed: int = 0) -> tuple[float, float]:
    """90% bootstrap range for the accuracy gap to the best approach, on the same questions."""
    differences = [score - reference for score, reference in zip(scores, best, strict=True)]
    generator = random.Random(seed)
    gaps = sorted(mean(generator.choices(differences, k=len(differences))) for _ in range(RESAMPLES))
    return gaps[int(0.05 * RESAMPLES)], gaps[int(0.95 * RESAMPLES) - 1]


def steady_cost(row: dict[str, Any], questions_per_hour: float, prices: Prices) -> float:
    """What this answer would cost in production at a given traffic level."""
    if row["approach"] != "full_prompt":
        return row["answer_cost"]
    usage = row["usage"]
    prompt = usage["input_tokens"] + usage["cache_write_tokens"] + usage["cache_read_tokens"]
    return full_prompt_input_cost(prompt, questions_per_hour, prices)[0] + (
        usage["output_tokens"] * prices.output / MILLION
    )


def summarize(rows: Sequence[dict[str, Any]], traffic: Sequence[float], prices: Prices) -> list[Summary]:
    cells: dict[int, dict[str, dict[str, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        cells[row["size"]][row["approach"]][row["question_id"]] = row
    summaries = []
    for size, by_approach in sorted(cells.items()):
        shared = sorted(set.intersection(*(set(answers) for answers in by_approach.values())))
        if not shared:
            continue
        scores = {
            approach: [float(answers[question_id]["correct"]) for question_id in shared]
            for approach, answers in by_approach.items()
        }
        best = max(scores, key=lambda approach: mean(scores[approach]))
        for approach, answers in by_approach.items():
            chosen = [answers[question_id] for question_id in shared]
            low, high = paired_gap(scores[approach], scores[best])
            if approach != best:
                # Seeing no disagreement in n questions still allows a true rate of about 3/n.
                low = min(low, -3 / len(shared))
            summaries.append(Summary(
                approach, size, len(shared), mean(scores[approach]),
                mean(row["completeness"] for row in chosen), median(row["seconds"] for row in chosen), low, high,
                {rate: mean(steady_cost(row, rate, prices) for row in chosen) for rate in traffic},
            ))
    return summaries


def choose(summaries: Sequence[Summary], size: int, rate: float) -> tuple[str, bool]:
    """The cheapest approach that is close enough, and whether an unclear one could still beat it."""
    here = [summary for summary in summaries if summary.size == size]
    winner = min(
        (summary for summary in here if summary.verdict == "close enough"),
        key=lambda summary: summary.cost_by_traffic[rate],
    )
    contested = any(
        summary.verdict == "unclear" and summary.cost_by_traffic[rate] < winner.cost_by_traffic[rate]
        for summary in here
    )
    return winner.approach, not contested


def render(summaries: Sequence[Summary], traffic: Sequence[float]) -> str:
    lines = [
        "| Size | Approach | Questions | Correct | Gap to best (90% range) | Verdict | Median time | "
        + " | ".join(f"Cost at {rate:g}/hour" for rate in traffic) + " |",
        "|" + "---|" * (7 + len(traffic)),
    ]
    for summary in summaries:
        costs = " | ".join(f"${summary.cost_by_traffic[rate]:.3f}" for rate in traffic)
        lines.append(
            f"| {summary.size:,} | {summary.approach} | {summary.questions} | {summary.accuracy:.0%} | "
            f"{summary.gap_low:+.0%} to {summary.gap_high:+.0%} | {summary.verdict} | "
            f"{summary.median_seconds:.1f} s | {costs} |"
        )
    lines += ["", "| Size | Questions per hour | Cheapest that is close enough | Settled? |", "|---|---|---|---|"]
    for size in sorted({summary.size for summary in summaries}):
        for rate in traffic:
            winner, settled = choose(summaries, size, rate)
            lines.append(f"| {size:,} | {rate:g} | {winner} | {'yes' if settled else 'no: needs more questions'} |")
    return "\n".join(lines)
