import base64
import json

import httpx2
import numpy
import pytest

from rag_crossover.retrieval import CANDIDATES, SETUPS, VectorIndex, gold_recall
from rag_crossover.voyage import LIST_PRICES, TokenLimit, VoyageClient
from tests.helpers import document_id, make_document, make_question


class FakeVoyage:
    """Answers like the Voyage API: "car" and "automobile" mean the same thing, and nothing else does."""

    def __init__(self, failures: int = 0) -> None:
        self.failures = failures
        self.requests: list[tuple[str, dict]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append((request.url.path, body))
        if self.failures:
            self.failures -= 1
            return httpx2.Response(429, json={"detail": "slow down"})
        if request.url.path.endswith("/rerank"):
            scores = [1.0 if "automobile" in text else 0.1 for text in body["documents"]]
            data = [{"index": place, "relevance_score": score} for place, score in enumerate(scores)]
            return httpx2.Response(200, json={"data": data[::-1], "usage": {"total_tokens": 1_000}})
        vectors = [[3.0, 0.0] if "car" in text or "automobile" in text else [0.0, 3.0] for text in body["input"]]
        data = [
            {"index": place, "embedding": base64.b64encode(numpy.array(vector, dtype="<f4").tobytes()).decode()}
            for place, vector in enumerate(vectors)
        ]
        return httpx2.Response(200, json={"data": data[::-1], "usage": {"total_tokens": 10 * len(vectors)}})


def make_client(tmp_path, server: FakeVoyage, limit: int = 1_000_000) -> VoyageClient:
    return VoyageClient("key", tmp_path / "voyage.sqlite", limit, httpx2.MockTransport(server), pause=0)


def test_vectors_keep_their_order_and_have_length_one(tmp_path):
    vectors = make_client(tmp_path, FakeVoyage()).embed_documents(["car", "boat", "automobile"])
    assert vectors.tolist() == [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]


def test_saved_documents_are_not_paid_for_again_even_after_a_restart(tmp_path):
    server = FakeVoyage()
    make_client(tmp_path, server).embed_documents(["car", "boat", "car"])
    again = make_client(tmp_path, server)
    assert again.embed_documents(["boat", "car", "tree"]).tolist() == [[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
    assert [body["input"] for _, body in server.requests] == [["car", "boat"], ["tree"]]
    assert again.tokens_used() == 30


def test_documents_and_questions_are_labeled_for_the_model(tmp_path):
    server = FakeVoyage()
    client = make_client(tmp_path, server)
    client.embed_documents(["car"])
    client.embed_query("car")
    assert [body["input_type"] for _, body in server.requests] == ["document", "query"]


def test_large_inputs_are_split_to_fit_one_request(tmp_path):
    server = FakeVoyage()
    make_client(tmp_path, server).embed_documents([f"{number} " + "x" * 90_000 for number in range(5)])
    assert [len(body["input"]) for _, body in server.requests] == [2, 2, 1]


def test_the_token_limit_stops_the_next_request(tmp_path):
    server = FakeVoyage()
    client = make_client(tmp_path, server, limit=100)
    with pytest.raises(TokenLimit):
        client.embed_documents(["x" * 1_000])
    assert server.requests == []


def test_busy_servers_are_retried_and_bad_requests_are_not(tmp_path):
    server = FakeVoyage(failures=2)
    assert make_client(tmp_path, server).embed_query("car").tolist() == [1.0, 0.0]
    assert len(server.requests) == 3
    refusing = VoyageClient(
        "key", tmp_path / "other.sqlite", 1_000, httpx2.MockTransport(lambda _: httpx2.Response(401)), pause=0
    )
    with pytest.raises(httpx2.HTTPStatusError):
        refusing.embed_query("car")


@pytest.mark.parametrize("setup", SETUPS)
def test_every_setup_finds_what_keywords_miss_and_reports_its_cost(tmp_path, setup):
    documents = [make_document(number) for number in range(30)] + [make_document(99, "automobile")]
    client = make_client(tmp_path, FakeVoyage())
    index = VectorIndex(documents, client, setup)
    before = client.query_cost
    assert index.search("car", 20)[0].document_id == document_id(99)
    expected = 10 * LIST_PRICES["voyage-4-large"] + (0 if setup == "vector" else 1_000 * LIST_PRICES["rerank-3"])
    assert before == 0 and client.query_cost == pytest.approx(expected / 1_000_000)


def test_reranking_sees_the_top_candidates_only(tmp_path):
    server = FakeVoyage()
    index = VectorIndex([make_document(number) for number in range(CANDIDATES + 30)], make_client(tmp_path, server), "vector_rerank")
    assert len(index.search("car", 20)) == 20
    assert len(server.requests[-1][1]["documents"]) == CANDIDATES


def test_unknown_setups_are_refused_before_any_request(tmp_path):
    server = FakeVoyage()
    with pytest.raises(ValueError, match="unknown setup"):
        VectorIndex([make_document(1)], make_client(tmp_path, server), "magic")
    assert server.requests == []


def test_recall_is_the_share_of_needed_documents_found():
    index = type("Index", (), {"search": lambda self, query, limit: chunks})()
    from rag_crossover.retrieval import split_document
    chunks = split_document(make_document(1)) + split_document(make_document(2))
    questions = [make_question(1, (1,)), make_question(2, (2, 3)), make_question(3, ())]
    assert gold_recall(index.search, questions, 20) == pytest.approx(0.75)


@pytest.mark.parametrize("name", ["scale-5m-vector", "scale-50m-vector"])
def test_paid_vector_runs_name_a_known_setup_or_are_refused(tmp_path, name):
    from pathlib import Path

    from rag_crossover.config import load_experiment

    setup = load_experiment(Path(__file__).parents[1] / "experiments" / f"{name}.toml").vector_setup
    server = FakeVoyage()
    if setup not in SETUPS:
        with pytest.raises(ValueError, match="unknown setup"):
            VectorIndex([make_document(1)], make_client(tmp_path, server), setup)
        assert server.requests == []


def test_the_key_comes_from_the_environment_or_the_untracked_file(tmp_path, monkeypatch):
    from rag_crossover.voyage import connect

    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="VOYAGE_API_KEY"):
        connect(tmp_path, 10)
    (tmp_path / ".env").write_text("OTHER=1\nVOYAGE_API_KEY='from-file'\n")
    assert connect(tmp_path, 10).http.headers["Authorization"] == "Bearer from-file"
    monkeypatch.setenv("VOYAGE_API_KEY", "from-environment")
    assert connect(tmp_path, 10).http.headers["Authorization"] == "Bearer from-environment"
