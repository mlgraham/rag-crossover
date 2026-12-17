import numpy
import pytest

from rag_crossover.corpus import Document
from rag_crossover.retrieval import CHUNK_CHARS, FileTools, HybridIndex, KeywordIndex, merge_rankings, split_document
from tests.helpers import document_id, make_document


def test_chunks_cover_the_whole_document():
    text = "Title\n" + "".join(f"{number:06d} " for number in range(1_000))
    chunks = split_document(Document(document_id(1), "jira", text))
    assert len(chunks) > 1 and len(split_document(make_document(1, length=CHUNK_CHARS))) == 1
    assert all(any(f"{number:06d}" in chunk.text for chunk in chunks) for number in range(1_000))
    assert all(chunk.text.startswith("Title\n") for chunk in chunks)


def test_keyword_search_finds_the_match_and_survives_odd_input():
    documents = [make_document(number) for number in range(30)] + [make_document(99, "the billing webhook retries")]
    index = KeywordIndex(documents)
    assert index.search('why do "billing" webhooks (retry)? AND OR NOT *', 20)[0].document_id == document_id(99)
    assert index.search("?!", 20) == []


def test_merging_rewards_agreement():
    assert merge_rankings([[1, 2, 3], [3, 1, 4]])[0] == 1


def test_hybrid_finds_what_keywords_miss_and_the_reranker_has_the_last_word():
    documents = [make_document(number) for number in range(30)] + [make_document(99, "automobile")]

    def embed(texts):
        return numpy.array([[1.0, 0.0] if "car" in text or "automobile" in text else [0.0, 1.0] for text in texts])

    def rerank(query, texts):
        return [1.0 if "automobile" in text else 0.0 for text in texts]

    assert KeywordIndex(documents).search("car", 20) == []
    assert HybridIndex(documents, embed, rerank).search("car", 20)[0].document_id == document_id(99)


def test_agent_search_says_when_results_are_cut_and_spreads_them():
    documents = [Document(document_id(number), "jira", "T\n" + "error here\n" * 50) for number in range(5)]
    text, failed = FileTools(documents).call("search", {"pattern": "ERROR"})
    assert not failed and "250 matching lines in 5 documents; showing 30" in text
    assert all(document.id in text for document in documents)


@pytest.mark.parametrize(
    ("name", "arguments"),
    [("search", {"pattern": "("}), ("read", {"document_id": "../../etc/passwd", "offset": 0}), ("shell", {})],
)
def test_bad_tool_calls_are_reported_to_the_model(name, arguments):
    assert FileTools([make_document(1)]).call(name, arguments)[1]


def test_read_pages_through_long_documents():
    tools = FileTools([make_document(1, length=20_000)])
    first, _ = tools.call("read", {"document_id": document_id(1), "offset": 0})
    second, _ = tools.call("read", {"document_id": document_id(1), "offset": 12_000})
    assert "[8000 more characters]" in first and "more characters" not in second


def test_line_anchors_match_inside_documents():
    tools = FileTools([Document(document_id(1), "jira", "Title\nowner: Ada\nend")])
    for pattern in ("^owner", "ada$", r"\Aowner"):
        assert tools.call("search", {"pattern": pattern})[0].startswith("1 matching lines")
