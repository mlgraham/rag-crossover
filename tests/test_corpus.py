import json
import zipfile
from collections import Counter

import pytest

from rag_crossover.corpus import CollectionBuilder, Library, load_questions, read_archive, sample_questions, split_of
from tests.helpers import document_id, make_document, make_question


def builder(count: int = 200) -> CollectionBuilder:
    return CollectionBuilder({document_id(number): 400 for number in range(count)}, 4.0, seed=1)


def test_collections_are_nested_and_always_hold_the_gold_documents():
    build = builder()
    group = build.group([make_question(1, (150, 199))], 1_000)[0]
    small, large = build.collection(group, 2_000), build.collection(group, 10_000)
    assert set(group.gold_ids) < set(small) < set(large)
    assert build.tokens(small) == 2_000
    assert build.tokens(large) == 10_000


def test_gold_documents_are_spread_through_the_order():
    build = builder()
    questions = [make_question(number, (number,)) for number in range(10)]
    group = build.group(questions, 1_000)[0]
    order = build.collection(group, 10_000)
    places = [order.index(gold) for gold in group.gold_ids]
    assert min(places) < 50 < max(places)
    assert order == build.collection(group, 10_000)


def test_groups_keep_gold_within_budget_and_lose_no_question():
    build = builder()
    questions = [make_question(number, (number, number + 50)) for number in range(20)]
    groups = build.group(questions, 1_000)
    assert all(build.tokens(group.gold_ids) <= 1_000 for group in groups)
    assert sorted(question.id for group in groups for question in group.questions) == sorted(
        question.id for question in questions
    )


def test_problems_are_errors_not_silent_gaps():
    build = builder(10)
    with pytest.raises(KeyError, match="not indexed"):
        build.group([make_question(1, (999,))], 1_000)
    with pytest.raises(ValueError, match="alone needs more"):
        build.group([make_question(1, (1, 2, 3))], 200)
    with pytest.raises(ValueError, match="not enough documents"):
        build.collection(build.group([make_question(1, (1,))], 1_000)[0], 5_000)


def test_sampling_keeps_the_type_mix_and_never_crosses_splits():
    questions = [make_question(number, kind="basic") for number in range(300)]
    questions += [make_question(number, kind="semantic") for number in range(300, 400)]
    questions += [make_question(number, kind="high_level") for number in range(400, 420)]
    chosen = sample_questions(questions, "test", 40, seed=3)
    kinds = Counter(question.type for question in chosen)
    assert len(chosen) == 40 and 27 <= kinds["basic"] <= 33 and "high_level" not in kinds
    assert all(split_of(question, 3) == "test" for question in chosen)
    assert chosen == sample_questions(list(reversed(questions)), "test", 40, seed=3)


def test_archive_round_trip(tmp_path):
    document = make_document(7, "Résumé parser fails")
    archive = tmp_path / "slice.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(f"sources/jira/{document.id}__some-slug.txt", document.text)
        handle.writestr("README.md", "ignored")
    library = Library(tmp_path / "index.sqlite")
    library.add(read_archive(archive))
    assert library.get([document.id]) == [document]
    assert library.sizes() == {document.id: len(document.text)}
    with pytest.raises(KeyError):
        library.get([document_id(8)])


def test_load_questions(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text(json.dumps({
        "question_id": "q1", "question_type": "basic", "source_types": ["jira"], "question": "Who?",
        "expected_doc_ids": [document_id(1)], "gold_answer": "Ada", "answer_facts": ["It was Ada"],
    }) + "\n")
    assert load_questions(path)[0].gold_ids == (document_id(1),)
