import pytest

from rag_crossover.config import ROOT, load_experiment
from rag_crossover.corpus import Group
from rag_crossover.costs import Usage, cost, full_prompt_input_cost, load_prices
from rag_crossover.planning import estimate
from tests.helpers import make_question

PRICES = load_prices("2026-12-16")
SONNET = PRICES["claude-sonnet-5-5"]


def test_cost_bills_each_kind_of_token_at_its_own_rate():
    million = 1_000_000
    assert cost(Usage(million, million, million, million), SONNET) == pytest.approx(2 + 10 + 2.5 + 0.1)


def test_caching_choice_follows_traffic():
    rare, rare_choice = full_prompt_input_cost(500_000, 0.01, SONNET)
    busy, busy_choice = full_prompt_input_cost(500_000, 1_000, SONNET)
    assert (rare_choice, busy_choice) == ("no cache", "5m cache")
    assert rare == pytest.approx(1.0)
    assert busy == pytest.approx(0.05)
    assert full_prompt_input_cost(500_000, 3, SONNET)[1] == "1h cache"


def test_estimate_matches_a_hand_calculation():
    experiment = load_experiment(ROOT / "experiments" / "pilot.toml")
    groups = [Group(0, (make_question(1), make_question(2)))]
    totals = estimate(experiment, groups, PRICES)
    tokens = sum(experiment.sizes)
    answers = len(experiment.sizes) * 2 * experiment.assumptions.answer_tokens * 10
    assert totals["full_prompt"] == pytest.approx((tokens * 2.5 + tokens * 0.1 + answers) / 1_000_000)
    assert set(totals) == {*experiment.approaches, "grading"}
