import pytest

from conftest import unique_id
from rag_lab.vector_store import QdrantIndex, run_collection


def test_run_collection_is_named_after_the_run() -> None:
    assert run_collection("abc") == "run-abc"


def test_ensure_collection_creates_once_and_checks_dimensions(
    qdrant_url: str,
) -> None:
    index = QdrantIndex(qdrant_url)
    name = unique_id("col")

    assert index.ensure_collection(name, 4) is True
    assert index.ensure_collection(name, 4) is False
    with pytest.raises(ValueError, match="has 4 dimensions, expected 8"):
        index.ensure_collection(name, 8)


def test_upsert_overwrites_and_count_filters_by_payload(qdrant_url: str) -> None:
    index = QdrantIndex(qdrant_url)
    name = unique_id("col")
    index.ensure_collection(name, 2)
    ids = [
        "00000000-0000-0000-0000-000000000001",
        "00000000-0000-0000-0000-000000000002",
    ]

    index.upsert(name, ids, [[1, 0], [0, 1]], [{"setup_id": "a"}, {"setup_id": "b"}])
    index.upsert(name, ids[:1], [[1, 0]], [{"setup_id": "b"}])  # same ID: replaced

    assert index.count(name, setup_id="a") == 0
    assert index.count(name, setup_id="b") == 2


def test_delete_points_by_filter_and_drop_collection(qdrant_url: str) -> None:
    index = QdrantIndex(qdrant_url)
    name = unique_id("col")
    index.ensure_collection(name, 2)
    ids = [
        "00000000-0000-0000-0000-000000000001",
        "00000000-0000-0000-0000-000000000002",
    ]
    index.upsert(name, ids, [[1, 0], [0, 1]], [{"run_id": "a"}, {"run_id": "b"}])

    index.delete_points(name, run_id="a")

    assert index.count(name) == 1
    with pytest.raises(ValueError, match="without a filter"):
        index.delete_points(name)
    index.delete_collection(name)
    index.delete_collection(name)  # missing is fine
    assert not index.exists(name)
