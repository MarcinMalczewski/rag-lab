import dataclasses
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest
from psycopg.types.json import Jsonb

from conftest import FakeEmbedder, unique_id
from rag_lab.chunker import chunk_document
from rag_lab.cli import main
from rag_lab.documents import Document
from rag_lab.indexing import index_chunks
from rag_lab.provenance import ProvenanceStore
from rag_lab.retrieval import search_run, search_run_within
from rag_lab.settings import get_settings
from rag_lab.setups import get_setup
from rag_lab.vector_store import QdrantIndex

QUESTIONS = Path(__file__).parents[1] / "data" / "sample" / "questions.jsonl"
DOCUMENT = Document("a", "one two three four five")
OLD_ID = "nomic-naive-100-0"


@pytest.fixture
def store(
    postgres_settings: None, monkeypatch: pytest.MonkeyPatch
) -> Iterator[ProvenanceStore]:
    schema = f"prefix_{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("PROVENANCE_SCHEMA", schema)
    monkeypatch.setenv("COLUMNS", "300")
    with ProvenanceStore(get_settings().postgres_dsn, schema) as store:
        yield store


def stored_definition(store: ProvenanceStore, setup_id: str) -> dict[str, object]:
    row = store._conn.execute(
        store._q("SELECT definition FROM {schema}.setups WHERE setup_id = %s"),
        (setup_id,),
    ).fetchone()
    assert row is not None
    return dict(row[0])


def test_minilm_definition_matches_what_was_stored_before_prefixes(
    store: ProvenanceStore,
) -> None:
    setup = get_setup("minilm-naive-100-0")
    before = dataclasses.asdict(setup)
    del before["embedding"]["query_prefix"], before["embedding"]["document_prefix"]
    store._conn.execute(
        store._q("INSERT INTO {schema}.setups (setup_id, definition) VALUES (%s, %s)"),
        (setup.id, Jsonb(before)),
    )

    store.register_setup(setup)  # must not report a changed definition

    assert stored_definition(store, setup.id) == before


def test_nomic_definition_records_its_prefixes(store: ProvenanceStore) -> None:
    store.register_setup(get_setup("nomic-prefixed-naive-100-0"))

    embedding = stored_definition(store, "nomic-prefixed-naive-100-0")["embedding"]

    assert isinstance(embedding, dict)
    assert embedding["query_prefix"] == "search_query: "
    assert embedding["document_prefix"] == "search_document: "


@pytest.mark.parametrize("old", ["nomic-naive-100-0", "nomic-naive-500-100"])
def test_replaced_setup_names_its_successor(old: str) -> None:
    successor = old.replace("nomic-", "nomic-prefixed-")

    with pytest.raises(ValueError, match=f"replaced by '{successor}'"):
        get_setup(old)
    assert get_setup(successor).id == successor


class QueryOnly:
    """Fails if a query is embedded as a document."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed(
        self,
        texts: Sequence[str],
        *,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        raise AssertionError("a query must not be embedded as a document")

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return FakeEmbedder(768).embed_query(text)


def complete_run(store: ProvenanceStore, index: QdrantIndex, setup_id: str) -> str:
    setup = dataclasses.replace(get_setup("nomic-prefixed-naive-100-0"), id=setup_id)
    store.register_setup(setup)
    corpus = unique_id("corpus")
    run_id = store.start_run(setup.id, "t", corpus)
    store.save_documents(corpus, [DOCUMENT])
    result = index_chunks(
        chunk_document(DOCUMENT, setup),
        setup,
        run_id,
        corpus,
        FakeEmbedder(768),
        index,
    )
    store.add_vector_refs(run_id, result.collection, result.point_ids)
    store.finish_run(run_id)
    return run_id


def test_search_embeds_the_query_as_a_query_and_returns_unprefixed_text(
    store: ProvenanceStore, qdrant_url: str
) -> None:
    index = QdrantIndex(qdrant_url)
    run_id = complete_run(store, index, "nomic-prefixed-naive-100-0")
    run = store.get_run(run_id)
    assert run is not None and run.collection is not None
    embedder = QueryOnly()

    plain = search_run("q", run, embedder, index, store)
    budgeted = search_run_within("q", run, embedder, index, store, 3)

    assert embedder.queries == ["q", "q"]
    assert plain.passages[0].text == DOCUMENT.text
    assert budgeted.passages[0].text == "one two three"
    chunk_id = plain.passages[0].chunk_id
    assert index.payload(run.collection, chunk_id)["text"] == DOCUMENT.text


def test_old_nomic_runs_cannot_be_searched_but_can_be_managed(
    store: ProvenanceStore,
    qdrant_url: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = complete_run(store, QdrantIndex(qdrant_url), OLD_ID)
    first, second = (
        store.save_evaluation(run_id, "q", "sum", 5, {"groups": {}}, [])
        for _ in range(2)
    )
    message = "replaced by 'nomic-prefixed-naive-100-0'"

    for arguments in (
        ["query", "q", "--run-id", run_id],
        ["query", "q", "--setup", OLD_ID],
        ["evaluate", "--run-id", run_id, "--questions", str(QUESTIONS)],
        ["evaluate", "--setup", OLD_ID, "--questions", str(QUESTIONS)],
        ["ingest", "x.jsonl", "--template", "jsonl-documents", "--setup", OLD_ID],
    ):
        assert main(arguments) == 1, arguments
        assert message in capsys.readouterr().out, arguments

    assert main(["runs"]) == 0
    assert OLD_ID in capsys.readouterr().out
    assert main(["evaluations"]) == 0
    assert main(["compare", "--eval-ids", first, second]) == 0
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["reset", "--run-id", run_id]) == 0
    assert store.get_run(run_id) is None
