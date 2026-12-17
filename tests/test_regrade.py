"""Second grading of the answers where two approaches got different grades."""

import json
from pathlib import Path

from rag_crossover.corpus import Question
from rag_crossover.costs import Prices, Usage
from rag_crossover.models import Reply
from rag_crossover.regrade import disagreements, regrade, with_second_grades

PRICES = Prices("test", 2.0, 10.0, 2.5, 4.0, 0.1)


class StrictGrader:
    """Says every answer is wrong, and counts its calls."""

    def __init__(self) -> None:
        self.calls = 0

    def send(self, system, messages, **options) -> Reply:
        self.calls += 1
        return Reply(json.dumps({"reason": "no", "correct": False, "supported_facts": []}), Usage(1000, 100), "end_turn")


def row(approach: str, question_id: str, correct: bool, size: int = 10) -> dict:
    return {"approach": approach, "size": size, "question_id": question_id, "correct": correct, "answer": "text"}


ROWS = [
    row("agent_search", "same", True), row("keyword_rag", "same", True),
    row("agent_search", "split", True), row("keyword_rag", "split", False),
    row("agent_search", "unpaired", True),
]


def question(question_id: str) -> Question:
    return Question(id=question_id, type="basic", text="?", gold_ids=(), answer="reference", facts=("fact",))


def test_only_answers_to_questions_with_different_grades_are_picked() -> None:
    assert [(picked["approach"], picked["question_id"]) for picked in disagreements(ROWS)] == [
        ("agent_search", "split"), ("keyword_rag", "split"),
    ]


def test_regrading_resumes_without_paying_twice(tmp_path: Path) -> None:
    grader = StrictGrader()
    questions = {name: question(name) for name in ("same", "split")}
    path = tmp_path / "regrades.jsonl"
    regrade(ROWS, questions, grader, "test-model", PRICES, path, limit=1.0)
    regrade(ROWS, questions, grader, "test-model", PRICES, path, limit=1.0)
    assert grader.calls == 2


def test_second_grades_replace_only_regraded_rows(tmp_path: Path) -> None:
    path = tmp_path / "regrades.jsonl"
    regraded = regrade(ROWS, {"split": question("split")}, StrictGrader(), "test-model", PRICES, path, limit=1.0)
    grades = [(kept["question_id"], kept["correct"]) for kept in with_second_grades(ROWS, regraded)]
    assert grades == [("same", True), ("same", True), ("split", False), ("split", False), ("unpaired", True)]
    assert ROWS[2]["correct"] is True
