"""Grade again, with a second model, every answer where two approaches got different grades.

Those questions alone decide the comparison, so checking them tests the result for little money.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rag_crossover.corpus import Question
from rag_crossover.costs import Prices, cost
from rag_crossover.grading import grade
from rag_crossover.models import Model

logger = logging.getLogger(__name__)

Row = dict[str, Any]
# More than any single grading call has cost.
WORST_CASE = 0.05


def key_of(row: Row) -> tuple[str, int, str]:
    return row["approach"], row["size"], row["question_id"]


def disagreements(rows: Sequence[Row]) -> list[Row]:
    """Every answer to a question whose answers at one size were not all graded the same."""
    by_question: dict[tuple[int, str], list[Row]] = defaultdict(list)
    for row in rows:
        by_question[row["size"], row["question_id"]].append(row)
    return [row for answers in by_question.values() if len({row["correct"] for row in answers}) > 1 for row in answers]


def regrade(
    rows: Sequence[Row],
    questions: dict[str, Question],
    judge: Model,
    judge_name: str,
    prices: Prices,
    path: Path,
    limit: float,
) -> list[Row]:
    """Second grades for the disagreements, saved as they arrive. Stops before passing `limit` dollars."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    grades = [json.loads(line) for line in lines]
    done = {key_of(saved) for saved in grades}
    for row in disagreements(rows):
        if key_of(row) in done:
            continue
        if sum(saved["grading_cost"] for saved in grades) + WORST_CASE > limit:
            raise RuntimeError(f"regrading stopped at {len(grades)} answers: the next could pass ${limit:.2f}")
        verdict = grade(judge, questions[row["question_id"]], row["answer"])
        saved = {
            "approach": row["approach"],
            "size": row["size"],
            "question_id": row["question_id"],
            "judge": judge_name,
            "first_correct": row["correct"],
            "correct": verdict.correct,
            "completeness": verdict.completeness,
            "grader_reason": verdict.reason,
            "grading_cost": cost(verdict.usage, prices),
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(saved, ensure_ascii=False) + "\n")
        grades.append(saved)
        logger.info("%s %s: first %s, second %s", row["approach"], row["question_id"], row["correct"], verdict.correct)
    return grades


def with_second_grades(rows: Sequence[Row], grades: Sequence[Row]) -> list[Row]:
    """Copies of the rows, using the second grade wherever there is one."""
    second = {key_of(saved): saved for saved in grades}
    return [
        {**row, "correct": second[key_of(row)]["correct"], "completeness": second[key_of(row)]["completeness"]}
        if key_of(row) in second else row
        for row in rows
    ]
