"""The numbers behind the findings page."""

import csv
import json
from pathlib import Path

import pytest

from rag_crossover.costs import Prices
from rag_crossover.site import export, head_to_head, sign_test, wilson

PRICES = Prices("test", 2.0, 10.0, 2.5, 4.0, 0.1)
USAGE = {"input_tokens": 10, "output_tokens": 5, "cache_write_tokens": 0, "cache_read_tokens": 0}


def row(approach: str, question_id: str, correct: bool) -> dict:
    return {
        "approach": approach, "size": 10, "question_id": question_id, "question_type": "basic", "correct": correct,
        "completeness": 1.0, "answer_cost": 0.01, "seconds": 2.0, "steps": 1, "usage": USAGE, "gold_seen": 1.0,
        "stop_reason": "end_turn",
    }


def test_statistics_match_known_values() -> None:
    assert sign_test(36, 17) == pytest.approx(0.0127, abs=0.0005)
    assert sign_test(5, 5) == 1.0
    assert wilson(50, 100) == pytest.approx((0.404, 0.596), abs=0.001)
    assert wilson(10, 10)[1] <= 1.0


def test_head_to_head_uses_only_shared_questions() -> None:
    rows = [row("agent_search", "a", True), row("keyword_rag", "a", False), row("agent_search", "b", True)]
    result = head_to_head(rows, 10, "agent_search", "keyword_rag")
    assert (result["questions"], result["agent_search_only"], result["keyword_rag_only"]) == (1, 1, 0)


def test_export_compares_every_pair_that_was_tested(tmp_path: Path) -> None:
    rows = [row("agent_search", "a", False), row("keyword_rag", "a", False), row("vector_rag", "a", True)]
    data = export(rows, [], PRICES, tmp_path)
    assert data["vector_vs_agent"][0]["vector_rag_only"] == 1
    assert data["vector_vs_keyword"][0]["vector_rag_only"] == 1
    assert export(rows[:2], [], PRICES, tmp_path)["vector_vs_agent"] == []


def test_export_keeps_both_grades(tmp_path: Path) -> None:
    rows = [row("agent_search", "a", True), row("keyword_rag", "a", False)]
    grades = [{"approach": "agent_search", "size": 10, "question_id": "a", "correct": False}]
    export(rows, grades, PRICES, tmp_path)
    cell = json.loads((tmp_path / "data.json").read_text())["cells"][0]
    assert (cell["correct"], cell["correct_second_grader"]) == (1, 0)
    saved = list(csv.DictReader((tmp_path / "answers.csv").open()))
    assert [(line["correct"], line["second_grade"]) for line in saved] == [("True", "False"), ("False", "")]
