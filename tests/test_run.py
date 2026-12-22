import json
from dataclasses import replace

import pytest

from rag_crossover.approaches import MAX_AGENT_STEPS, AgentSearch, FullPrompt, Retrieval
from rag_crossover.config import ROOT, load_experiment
from rag_crossover.corpus import CollectionBuilder, Library
from rag_crossover.costs import Usage, load_prices
from rag_crossover.grading import grade
from rag_crossover.models import Reply, ToolCall
from rag_crossover.reporting import choose, render, summarize
from rag_crossover.runner import BudgetReached, Ledger, run
from tests.helpers import ScriptedModel, document_id, make_document, make_question, text_reply

PRICES = load_prices("2026-12-16")
VERDICT = text_reply(json.dumps({"reason": "ok", "correct": True, "supported_facts": [1, 1, 9]}))


def tool_reply(name: str, **arguments) -> Reply:
    return Reply("", Usage(5, 5), "tool_use", (ToolCall("call", name, arguments),), raw_content=["blocks"])


def test_full_prompt_keeps_the_cached_part_identical_between_questions():
    model = ScriptedModel(text_reply(f"Yes.\nSources: {document_id(2)}, {document_id(2)}"))
    approach = FullPrompt(model, [make_document(1), make_document(2)])
    answer = approach.answer(make_question(1))
    approach.answer(make_question(2))
    assert (answer.text, answer.sources) == ("Yes.", (document_id(2),))
    assert model.requests[0]["system"] == model.requests[1]["system"]
    assert "fact 1" not in model.requests[0]["system"]


def test_agent_loop_adds_up_usage_and_records_what_it_saw():
    model = ScriptedModel(
        tool_reply("search", pattern="Title 2"), tool_reply("read", document_id=document_id(2), offset=0),
        text_reply("Done.\nSources: none", Usage(5, 5)),
    )
    answer = AgentSearch(model, [make_document(1), make_document(2)]).answer(make_question(1))
    assert (answer.text, answer.steps, answer.usage) == ("Done.", 3, Usage(15, 15))
    assert answer.seen_ids == (document_id(2),)
    assert model.requests[1]["messages"][1] == {"role": "assistant", "content": ["blocks"]}


def test_agent_must_answer_on_its_last_step():
    model = ScriptedModel(tool_reply("search", pattern="x"))
    answer = AgentSearch(model, [make_document(1)]).answer(make_question(1))
    assert answer.steps == MAX_AGENT_STEPS == len(model.requests)
    assert [request["allow_tools"] for request in model.requests] == [True] * (MAX_AGENT_STEPS - 1) + [False]


def test_grader_ignores_repeated_and_invented_fact_numbers():
    result = grade(ScriptedModel(VERDICT), make_question(1), "answer")
    assert result.correct and result.completeness == 0.5


def test_empty_answers_fail_without_a_paid_call_and_cut_off_grading_is_an_error():
    model = ScriptedModel(text_reply("{", stop_reason="max_tokens"))
    assert not grade(model, make_question(1), " ").correct and model.requests == []
    with pytest.raises(RuntimeError, match="stopped early"):
        grade(model, make_question(1), "answer")


def setup_run(tmp_path, limit: float):
    experiment = replace(
        load_experiment(ROOT / "experiments" / "pilot.toml"),
        sizes=(1_000, 2_000), approaches=("full_prompt", "keyword_rag"),
    )
    library = Library(tmp_path / "index.sqlite")
    library.add(make_document(number) for number in range(50))
    builder = CollectionBuilder(library.sizes(), 4.0, seed=1)
    groups = builder.group([make_question(number, (number,)) for number in range(3)], 500)
    ledger = Ledger(tmp_path / "runs" / "results.jsonl", limit)
    model, judge = ScriptedModel(text_reply("A.\nSources: none")), ScriptedModel(VERDICT)

    def go():
        run(experiment, library, builder, groups, model, judge, PRICES, ledger, lambda: pytest.fail("not needed"))

    return go, ledger, model


def test_run_resumes_without_paying_twice(tmp_path):
    go, ledger, model = setup_run(tmp_path, 50)
    go()
    assert len(ledger.rows) == len(model.requests) == 12
    go()
    assert len(model.requests) == 12
    reopened = Ledger(ledger.path, 50)
    assert reopened.done == ledger.done and reopened.spent == pytest.approx(ledger.spent)
    assert all(row["gold_seen"] == 1.0 for row in ledger.rows if row["approach"] == "full_prompt")


def test_search_fees_count_toward_the_cost_and_the_limit():
    fees = iter([0.0, 0.002])
    approach = Retrieval(ScriptedModel(text_reply("A.\nSources: none")), lambda query, limit: [], 20, lambda: next(fees))
    assert approach.answer(make_question(1)).search_cost == pytest.approx(0.002)


def test_vector_rag_runs_with_its_own_search_and_saves_the_fee(tmp_path):
    from rag_crossover.voyage import VoyageClient
    from tests.test_voyage import FakeVoyage, httpx2

    experiment = replace(
        load_experiment(ROOT / "experiments" / "pilot.toml"),
        sizes=(1_000,), approaches=("vector_rag",), vector_setup="hybrid_rerank",
    )
    library = Library(tmp_path / "index.sqlite")
    library.add(make_document(number) for number in range(50))
    builder = CollectionBuilder(library.sizes(), 4.0, seed=1)
    groups = builder.group([make_question(1, (1,))], 500)
    ledger = Ledger(tmp_path / "runs" / "results.jsonl", 50)
    client = VoyageClient("key", tmp_path / "v.sqlite", 10**6, httpx2.MockTransport(FakeVoyage()), pause=0)
    run(
        experiment, library, builder, groups, ScriptedModel(text_reply("A.\nSources: none")), ScriptedModel(VERDICT),
        PRICES, ledger, lambda: pytest.fail("not needed"), lambda: client,
    )
    (row,) = ledger.rows
    assert (row["approach"], row["setup"], row["excerpts"]) == ("vector_rag", "hybrid_rerank", 20)
    assert row["search_cost"] > 0 and row["answer_cost"] > row["search_cost"]


def test_run_stops_before_the_limit(tmp_path):
    go, _, model = setup_run(tmp_path, 0.01)
    with pytest.raises(BudgetReached):
        go()
    assert model.requests == []


def make_rows(approach: str, correct: list[bool], dollars: float, tokens: int = 0) -> list[dict]:
    return [{
        "approach": approach, "size": 1_000, "question_id": f"q{number}", "correct": value, "completeness": 1.0,
        "seconds": 1.0, "answer_cost": dollars,
        "usage": {"input_tokens": 0, "output_tokens": 0, "cache_write_tokens": 0, "cache_read_tokens": tokens},
    } for number, value in enumerate(correct)]


def test_decision_rule_picks_cheap_but_only_when_accurate_enough():
    prices = PRICES["claude-sonnet-5-5"]
    best = [True] * 95 + [False] * 5
    rows = make_rows("agent_search", best, 0.10) + make_rows("keyword_rag", [False] * 60 + [True] * 40, 0.01)
    rows += make_rows("full_prompt", best, 0.0, tokens=500_000)
    summaries = summarize(rows, (0.1, 1_000.0), prices)
    verdicts = {summary.approach: summary.verdict for summary in summaries}
    assert verdicts == {"agent_search": "close enough", "full_prompt": "close enough", "keyword_rag": "worse"}
    assert choose(summaries, 1_000, 0.1) == ("agent_search", True)
    assert choose(summaries, 1_000, 1_000.0) == ("full_prompt", True)
    assert "keyword_rag" in render(summaries, (0.1, 1_000.0))


def test_small_samples_are_reported_as_unsettled():
    prices = PRICES["claude-sonnet-5-5"]
    rows = make_rows("agent_search", [True] * 9 + [False], 0.10)
    rows += make_rows("keyword_rag", [True] * 8 + [False] * 2, 0.01)
    assert choose(summarize(rows, (1.0,), prices), 1_000, 1.0) == ("agent_search", False)


def test_a_tie_on_few_questions_is_not_proof():
    prices = PRICES["claude-sonnet-5-5"]
    rows = make_rows("full_prompt", [True] * 50, 0.0, tokens=500_000) + make_rows("agent_search", [True] * 50, 0.01)
    assert choose(summarize(rows, (1.0,), prices), 1_000, 1.0) == ("full_prompt", False)
