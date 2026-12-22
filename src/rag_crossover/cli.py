"""Command line: index, plan, recall, run, report, regrade, site."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

from rag_crossover.config import ROOT, Experiment, load_experiment
from rag_crossover.corpus import CollectionBuilder, Group, Library, load_questions, read_archive, sample_questions
from rag_crossover.costs import Prices, full_prompt_input_cost, load_prices
from rag_crossover.planning import estimate
from rag_crossover.regrade import regrade, with_second_grades
from rag_crossover.reporting import render, summarize
from rag_crossover.retrieval import SETUPS
from rag_crossover.runner import BudgetReached, Ledger, run

DATA = ROOT / "data"
INDEX = DATA / "documents.sqlite"
TRAFFIC = (0.1, 1.0, 10.0, 100.0)


def prepare(experiment: Experiment, library: Library) -> tuple[CollectionBuilder, list[Group]]:
    pool = load_questions(DATA / "questions.jsonl")
    if experiment.multi_document_only:
        pool = [question for question in pool if len(question.gold_ids) > 1]
    questions = sample_questions(pool, experiment.split, experiment.questions, experiment.seed)
    builder = CollectionBuilder(library.sizes(), experiment.assumptions.chars_per_token, experiment.seed)
    return builder, builder.group(questions, int(experiment.sizes[0] * experiment.max_gold_share))


def command_index(archives: list[Path]) -> None:
    library = Library(INDEX)
    for archive in archives:
        library.add(read_archive(archive))
        print(f"indexed {archive.name}: {len(library.sizes()):,} documents so far")


def command_plan(experiment: Experiment, prices: dict[str, Prices]) -> None:
    builder, groups = prepare(experiment, Library(INDEX))
    print(f"{experiment.questions} questions in {len(groups)} groups: {[len(group.questions) for group in groups]}")
    for size in experiment.sizes:
        counts = [len(builder.collection(group, size)) for group in groups]
        print(f"  {size:>10,} tokens: {min(counts):,} to {max(counts):,} documents")
    totals = estimate(experiment, groups, prices)
    for name, dollars in totals.items():
        print(f"  {name:<14} ${dollars:>8.2f}")
    print(f"  {'total':<14} ${sum(totals.values()):>8.2f}  (estimate from [assumptions], not a quote)")
    print("\nFull prompt, expected input cost per question by traffic:")
    for size in experiment.sizes:
        cells = []
        for rate in TRAFFIC:
            dollars, choice = full_prompt_input_cost(size, rate, prices[experiment.model])
            cells.append(f"{rate:g}/h ${dollars:.3f} ({choice})")
        print(f"  {size:>10,}: " + ", ".join(cells))


def command_recall(experiment: Experiment, setups: list[str], token_limit: int) -> None:
    """Compare search setups by the needed documents they find. Uses Voyage, but calls no answering model."""
    from rag_crossover.retrieval import KeywordIndex, VectorIndex, gold_recall
    from rag_crossover.voyage import connect

    client = connect(ROOT, token_limit)
    library = Library(INDEX)
    builder, groups = prepare(experiment, library)
    for size in experiment.sizes:
        scores: dict[str, list[tuple[float, int]]] = {}
        for group in groups:
            documents = library.get(builder.collection(group, size))
            count = sum(bool(question.gold_ids) for question in group.questions)
            if not count:
                continue
            searches = {"keyword": KeywordIndex(documents).search}
            searches |= {setup: VectorIndex(documents, client, setup).search for setup in setups}
            for name, search in searches.items():
                share = gold_recall(search, group.questions, experiment.excerpts)
                scores.setdefault(name, []).append((share, count))
        for name, parts in scores.items():
            share = sum(part * count for part, count in parts) / sum(count for _, count in parts)
            print(f"{size:>10,}  {name:<14} {share:.1%} of needed documents in {experiment.excerpts} excerpts")
    print(f"{client.tokens_used():,} Voyage tokens used in all")


def command_run(experiment: Experiment, prices: dict[str, Prices], limit: float, token_limit: int) -> None:
    from rag_crossover.models import AnthropicModel
    from rag_crossover.retrieval import local_models

    library = Library(INDEX)
    builder, groups = prepare(experiment, library)
    model = AnthropicModel(experiment.model, experiment.effort)
    documents = library.get(builder.collection(groups[0], experiment.sizes[-1])[:250])
    rendered = "".join(document.render() for document in documents)
    # Collections are sized by document text, but the model also reads the tags around each document.
    ratio = sum(len(document.text) for document in documents) / model.count_tokens(rendered)
    print(f"measured {ratio:.2f} characters per token; the plan assumed {experiment.assumptions.chars_per_token}")
    if abs(ratio / experiment.assumptions.chars_per_token - 1) > 0.05:
        raise SystemExit("More than 5% off: update chars_per_token, plan again, then run.")
    ledger = Ledger(ROOT / "runs" / experiment.name / "results.jsonl", limit)
    loaded = None

    def models_once():
        nonlocal loaded
        loaded = loaded or local_models()
        return loaded

    client = None

    def voyage_once():
        nonlocal client
        from rag_crossover.voyage import connect

        client = client or connect(ROOT, token_limit)
        return client

    judge = AnthropicModel(experiment.judge, "low")
    try:
        run(experiment, library, builder, groups, model, judge, prices, ledger, models_once, voyage_once)
    except BudgetReached as reached:
        print(f"Stopped: {reached}")
    print(f"{len(ledger.rows)} answers, ${ledger.spent:.2f}")


def command_report(experiments: list[Experiment], prices: dict[str, Prices], check: int) -> None:
    """Report one experiment, or several that split the same questions between approaches."""
    experiment = experiments[0]
    folder = ROOT / "runs" / experiment.name
    rows = [
        json.loads(line)
        for part in experiments
        for line in (ROOT / "runs" / part.name / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    print(render(summarize(rows, TRAFFIC, prices[experiment.model]), TRAFFIC))
    if check:
        questions = {question.id: question for question in load_questions(DATA / "questions.jsonl")}
        picked = random.Random(experiment.seed).sample(rows, min(check, len(rows)))
        blind = "\n\n".join(
            f"## {number}\n**Question:** {questions[row['question_id']].text}\n\n"
            f"**Reference:** {questions[row['question_id']].answer}\n\n**Answer:** {row['answer']}\n\n"
            f"**Your verdict (correct or not):** "
            for number, row in enumerate(picked, start=1)
        )
        key = [{"number": number, "grader": row["correct"]} for number, row in enumerate(picked, start=1)]
        (folder / "hand-check.md").write_text(blind + "\n", encoding="utf-8")
        (folder / "hand-check-key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
        print(f"\nWrote {len(picked)} answers to {folder / 'hand-check.md'}. Grade them before opening the key.")


def command_regrade(experiments: list[Experiment], prices: dict[str, Prices], judge_name: str, limit: float) -> None:
    """Second grades for the questions that decide the comparison, then the report using them."""
    from rag_crossover.models import AnthropicModel

    rows = [
        json.loads(line)
        for part in experiments
        for line in (ROOT / "runs" / part.name / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    questions = {question.id: question for question in load_questions(DATA / "questions.jsonl")}
    path = ROOT / "runs" / experiments[0].name / "regrades.jsonl"
    grades = regrade(
        rows, questions, AnthropicModel(judge_name, "low"), judge_name, prices[judge_name], path, limit
    )
    changed = sum(saved["correct"] != saved["first_correct"] for saved in grades)
    spent = sum(saved["grading_cost"] for saved in grades)
    print(f"{len(grades)} answers graded again for ${spent:.2f}; {changed} grades changed\n")
    print(render(summarize(with_second_grades(rows, grades), TRAFFIC, prices[experiments[0].model]), TRAFFIC))


def command_site(folders: list[Path], prices: dict[str, Prices]) -> None:
    """Build the findings page's data from published result folders."""
    from rag_crossover.site import export

    def read(name: str) -> list[dict]:
        return [
            json.loads(line)
            for folder in folders if (folder / name).exists()
            for line in (folder / name).read_text(encoding="utf-8").splitlines()
        ]

    data = export(read("results.jsonl"), read("regrades.jsonl"), prices["claude-sonnet-5-5"], ROOT / "docs")
    print(json.dumps({name: rows for name, rows in data.items() if "_vs_" in name}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-crossover", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="index downloaded benchmark archives")
    index.add_argument("archives", nargs="+", type=Path)
    plan = commands.add_parser("plan", help="show collections and estimated cost; calls no model")
    execute = commands.add_parser("run", help="call paid models, up to a spending limit")
    execute.add_argument("--max-usd", type=float, required=True, help="stop before spending more than this")
    recall = commands.add_parser("recall", help="compare search setups; uses Voyage but no answering model")
    recall.add_argument("--setups", nargs="+", default=list(SETUPS), choices=SETUPS)
    for command in (execute, recall):
        command.add_argument("--max-voyage-tokens", type=int, default=150_000_000, help="limit across all runs")
    report = commands.add_parser("report", help="summarize results")
    report.add_argument("--hand-check", type=int, default=0, metavar="N", help="also export N answers to grade blind")
    for command in (plan, execute, recall):
        command.add_argument("experiment", type=Path)
    again = commands.add_parser("regrade", help="second grades where approaches disagree; paid")
    again.add_argument("--judge", default="claude-sonnet-5-5")
    again.add_argument("--max-usd", type=float, required=True, help="stop before spending more than this")
    for command in (report, again):
        command.add_argument("experiments", nargs="+", type=Path)
    page = commands.add_parser("site", help="build the findings page's data from result folders")
    page.add_argument("folders", nargs="+", type=Path)
    page.add_argument("--prices", default="2026-12-16")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx2").setLevel(logging.WARNING)

    if arguments.command == "index":
        command_index(arguments.archives)
        return
    if arguments.command == "site":
        command_site(arguments.folders, load_prices(arguments.prices))
        return
    if arguments.command == "report":
        experiments = [load_experiment(path) for path in arguments.experiments]
        command_report(experiments, load_prices(experiments[0].prices), arguments.hand_check)
        return
    if arguments.command == "regrade":
        experiments = [load_experiment(path) for path in arguments.experiments]
        command_regrade(experiments, load_prices(experiments[0].prices), arguments.judge, arguments.max_usd)
        return
    experiment = load_experiment(arguments.experiment)
    if arguments.command == "recall":
        command_recall(experiment, arguments.setups, arguments.max_voyage_tokens)
        return
    prices = load_prices(experiment.prices)
    if arguments.command == "plan":
        command_plan(experiment, prices)
    else:
        command_run(experiment, prices, arguments.max_usd, arguments.max_voyage_tokens)


if __name__ == "__main__":
    main()
