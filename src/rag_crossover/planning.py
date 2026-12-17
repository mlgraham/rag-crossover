"""Estimate what an experiment costs before anything is sent to a paid model."""

from __future__ import annotations

from collections.abc import Sequence

from rag_crossover.config import Assumptions, Experiment
from rag_crossover.corpus import Group
from rag_crossover.costs import Prices, Usage, cost


def expected_usage(approach: str, size: int, position: int, assumptions: Assumptions) -> Usage:
    """Expected tokens for one question. `position` is its place in the group, from 0."""
    if approach == "full_prompt":
        if position == 0:
            return Usage(output_tokens=assumptions.answer_tokens, cache_write_tokens=size)
        return Usage(output_tokens=assumptions.answer_tokens, cache_read_tokens=size)
    if approach == "agent_search":
        return Usage(
            output_tokens=assumptions.agent_output_tokens,
            cache_write_tokens=assumptions.agent_new_tokens,
            cache_read_tokens=assumptions.agent_reread_tokens,
        )
    return Usage(input_tokens=assumptions.retrieved_tokens, output_tokens=assumptions.answer_tokens)


def estimate(experiment: Experiment, groups: Sequence[Group], prices: dict[str, Prices]) -> dict[str, float]:
    """Dollars per approach, plus grading."""
    assumptions = experiment.assumptions
    totals = {
        approach: sum(
            cost(expected_usage(approach, size, position, assumptions), prices[experiment.model])
            for size in experiment.sizes
            for group in groups
            for position in range(len(group.questions))
        )
        for approach in experiment.approaches
    }
    answers = len(experiment.sizes) * len(experiment.approaches) * sum(len(group.questions) for group in groups)
    grading = Usage(assumptions.judge_input_tokens, assumptions.judge_output_tokens)
    totals["grading"] = answers * cost(grading, prices[experiment.judge])
    return totals
