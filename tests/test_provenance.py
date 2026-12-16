import dataclasses
from collections.abc import Iterator

import psycopg
import pytest

from conftest import unique_id
from rag_lab.documents import Document
from rag_lab.provenance import ProvenanceStore
from rag_lab.questions import QuestionSet, StoredQuestion
from rag_lab.settings import get_settings
from rag_lab.setups import Setup, get_setup


@pytest.fixture
def store(postgres_settings: None) -> Iterator[ProvenanceStore]:
    settings = get_settings()
    with ProvenanceStore(settings.postgres_dsn, settings.provenance_schema) as store:
        yield store


def unique_setup() -> Setup:
    return dataclasses.replace(
        get_setup("nomic-prefixed-naive-100-0"), id=unique_id("setup")
    )


def test_run_lifecycle_and_vector_refs(store: ProvenanceStore) -> None:
    setup = unique_setup()
    store.register_setup(setup)
    run_id = store.start_run(setup.id, "jsonl-documents", "v1")
    assert store.run_status(run_id) == "running"
    store.add_vector_refs(run_id, "col", [unique_id("b"), unique_id("a")])
    store.finish_run(run_id)
    assert store.run_status(run_id) == "complete"
    assert len(store.vector_refs(setup.id)) == 2


def test_register_setup_is_idempotent_but_immutable(store: ProvenanceStore) -> None:
    setup = unique_setup()
    store.register_setup(setup)
    store.register_setup(setup)
    with pytest.raises(ValueError, match="immutable"):
        store.register_setup(dataclasses.replace(setup, retrieval_mode="hybrid"))


def test_run_requires_registered_setup(store: ProvenanceStore) -> None:
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        store.start_run(unique_id("missing"), "t")


def test_documents_round_trip_and_are_immutable_per_corpus(
    store: ProvenanceStore,
) -> None:
    v1, v2 = unique_id("v1"), unique_id("v2")
    documents = [
        Document("b", "text b", None, {}),
        Document("a", "text a", "Title", {"topic": "x"}),
    ]
    store.save_documents(v1, documents)
    store.save_documents(v1, [Document("a", "changed", None, {})])
    store.save_documents(v2, [Document("a", "other corpus", None, {})])

    assert store.load_documents(v1) == [documents[1], documents[0]]
    assert [d.text for d in store.load_documents(v2)] == ["other corpus"]
    assert store.load_documents(unique_id("missing")) == []


def test_questions_round_trip_and_are_immutable_per_version(
    store: ProvenanceStore,
) -> None:
    v1, v2 = unique_id("q1"), unique_id("q2")
    questions = [StoredQuestion("b", "second"), StoredQuestion("a", "first")]
    store.save_question_set(v1, "data/first.jsonl", "first.jsonl", questions)
    store.save_question_set(
        v1, "data/other.jsonl", "other.jsonl", [StoredQuestion("a", "changed")]
    )
    store.save_question_set(
        v2, "https://example.test/a/", None, [StoredQuestion("a", "other set")]
    )

    assert store.get_question_set(v1) == QuestionSet(
        v1, "data/first.jsonl", "first.jsonl"
    )
    assert store.load_question_set(v1) == [questions[1], questions[0]]
    assert store.count_questions(v1) == 2
    assert store.get_question_set(v2) == QuestionSet(
        v2, "https://example.test/a/", None
    )
    assert [q.text for q in store.load_question_set(v2)] == ["other set"]
    assert store.get_question_set(unique_id("missing")) is None
    assert store.load_question_set(unique_id("missing")) == []


def test_deleting_a_question_set_deletes_its_questions(
    store: ProvenanceStore,
) -> None:
    sha = unique_id("gone")
    store.save_question_set(sha, "data/q.jsonl", "q.jsonl", [StoredQuestion("a", "q")])

    store.delete_question_set(sha)

    assert store.get_question_set(sha) is None
    assert store.load_question_set(sha) == []
    store.delete_question_set(sha)


def test_find_question_set_matches_a_checksum_prefix(store: ProvenanceStore) -> None:
    sha = "a1b2c3d4e5f6" + "ab" * 26
    store.save_question_set(sha, "data/q.jsonl", "q.jsonl", [StoredQuestion("a", "q")])

    assert store.find_question_set(sha) == QuestionSet(sha, "data/q.jsonl", "q.jsonl")
    assert store.find_question_set(sha[:12].upper()) == QuestionSet(
        sha, "data/q.jsonl", "q.jsonl"
    )


def test_find_question_set_rejects_a_bad_checksum(store: ProvenanceStore) -> None:
    prefix = "abcdefabcdef"
    store.save_question_set(
        prefix + "a" * 52, "data/a.jsonl", "a.jsonl", [StoredQuestion("a", "q")]
    )
    store.save_question_set(
        prefix + "b" * 52, "data/b.jsonl", "b.jsonl", [StoredQuestion("b", "q")]
    )

    with pytest.raises(ValueError, match="at least 12 hexadecimal"):
        store.find_question_set("abc")
    with pytest.raises(ValueError, match="No question set matches"):
        store.find_question_set("0123456789ab")
    with pytest.raises(ValueError, match="more than one question set"):
        store.find_question_set(prefix)
