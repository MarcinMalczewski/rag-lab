import dataclasses
import json
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import psycopg
import pytest
from psycopg import sql

from conftest import FakeEmbedder, unique_id
from rag_lab.cli import main
from rag_lab.provenance import ProvenanceStore, Run
from rag_lab.runs import find_run, reset_run, searchable_run, validate_run_name
from rag_lab.settings import get_settings
from rag_lab.setups import Setup, get_setup
from rag_lab.vector_store import QdrantIndex


@pytest.fixture
def store(postgres_settings: None) -> Iterator[ProvenanceStore]:
    settings = get_settings()
    with ProvenanceStore(settings.postgres_dsn, settings.provenance_schema) as store:
        yield store


def new_setup(store: ProvenanceStore) -> Setup:
    setup = dataclasses.replace(
        get_setup("nomic-prefixed-naive-100-0"), id=unique_id("setup")
    )
    store.register_setup(setup)
    return setup


@pytest.mark.parametrize("name", ["a", "nfcorpus-baseline_2", "12"])
def test_valid_run_names(name: str) -> None:
    validate_run_name(name)


@pytest.mark.parametrize("name", ["", "Upper", "with space", "a.b", "a\n"])
def test_invalid_run_names(name: str) -> None:
    with pytest.raises(ValueError, match="Invalid run name"):
        validate_run_name(name)


def test_name_is_unique_across_setups(store: ProvenanceStore) -> None:
    name = unique_id("name")
    store.start_run(new_setup(store).id, "t", name=name)

    with pytest.raises(ValueError, match="already in use"):
        store.start_run(new_setup(store).id, "t", name=name)


def test_unnamed_runs_do_not_conflict(store: ProvenanceStore) -> None:
    setup = new_setup(store)

    assert store.start_run(setup.id, "t") != store.start_run(setup.id, "t")


def test_failed_run_releases_its_name_but_keeps_it(store: ProvenanceStore) -> None:
    setup, name = new_setup(store), unique_id("name")
    failed = store.start_run(setup.id, "t", name=name)
    store.finish_run(failed, "failed")

    retry = store.start_run(setup.id, "t", name=name, source="file.jsonl")

    assert find_run(store, run_name=name).run_id == retry
    old = find_run(store, run_id=failed)
    assert (old.name, old.status) == (name, "failed")
    assert find_run(store, run_id=retry).source == "file.jsonl"


@pytest.mark.parametrize("run_id", ["not-a-uuid", str(uuid.uuid4())])
def test_unknown_run_id(store: ProvenanceStore, run_id: str) -> None:
    with pytest.raises(ValueError, match="No run with id"):
        find_run(store, run_id=run_id)


def test_unknown_run_name(store: ProvenanceStore) -> None:
    with pytest.raises(ValueError, match="No run named"):
        find_run(store, run_name=unique_id("missing"))


def test_only_complete_runs_with_vectors_are_searchable(
    store: ProvenanceStore,
) -> None:
    setup = new_setup(store)
    run_id = store.start_run(setup.id, "t", "corpus")
    with pytest.raises(ValueError, match="status 'running'"):
        searchable_run(store, run_id=run_id)

    store.finish_run(run_id)
    with pytest.raises(ValueError, match="no vectors left"):
        searchable_run(store, run_id=run_id)
    with pytest.raises(ValueError, match="no complete run"):
        searchable_run(store, setup_id=setup.id)

    store.add_vector_refs(run_id, f"run-{run_id}", [unique_id("p")])
    assert searchable_run(store, setup_id=setup.id).run_id == run_id


def indexed_run(
    store: ProvenanceStore, index: QdrantIndex, collection: str | None = None
) -> Run:
    """A complete run with two points, optionally in a shared collection."""
    run_id = store.start_run(new_setup(store).id, "t", "c", name=unique_id("name"))
    name = collection or f"run-{run_id}"
    index.ensure_collection(name, 2)
    ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    index.upsert(name, ids, [[1, 0], [0, 1]], [{"run_id": run_id}] * 2)
    store.add_vector_refs(run_id, name, ids)
    store.finish_run(run_id)
    return find_run(store, run_id=run_id)


def test_reset_deletes_the_run_its_vectors_and_evaluations(
    store: ProvenanceStore, qdrant_url: str
) -> None:
    index = QdrantIndex(qdrant_url)
    run, other = indexed_run(store, index), indexed_run(store, index)
    for each in (run, other):
        store.save_evaluation(each.run_id, "q", "sum", 5, {}, [])
    assert run.name is not None and run.points == 2

    reset_run(run, index, store)

    assert store.get_run(run.run_id) is None
    assert store.vector_refs(run.setup_id) == []
    assert store.count_evaluations(run.run_id) == 0
    assert not index.exists(f"run-{run.run_id}")
    assert store.count_evaluations(other.run_id) == 1  # others are untouched
    store.start_run(run.setup_id, "t", name=run.name)  # name is free again


def test_reset_of_a_shared_collection_only_removes_that_run(
    store: ProvenanceStore, qdrant_url: str
) -> None:
    index = QdrantIndex(qdrant_url)
    shared = unique_id("shared")
    first = indexed_run(store, index, shared)
    second = indexed_run(store, index, shared)

    reset_run(first, index, store)

    assert index.count(shared, run_id=first.run_id) == 0
    assert index.count(shared, run_id=second.run_id) == 2

    reset_run(second, index, store)

    assert not index.exists(shared)  # dropped once empty


def test_migration_upgrades_old_tables_and_records_shared_collections(
    postgres_settings: None,
) -> None:
    dsn = get_settings().postgres_dsn
    schema = f"old_{uuid.uuid4().hex[:8]}"
    kept, overwritten = str(uuid.uuid4()), str(uuid.uuid4())
    with psycopg.connect(dsn, autocommit=True) as conn:
        for statement in (
            "CREATE SCHEMA {s}",
            "CREATE TABLE {s}.setups (setup_id TEXT PRIMARY KEY, "
            "definition JSONB NOT NULL, registered_at TIMESTAMPTZ DEFAULT now())",
            "CREATE TABLE {s}.runs (run_id UUID PRIMARY KEY, "
            "setup_id TEXT NOT NULL, template_id TEXT NOT NULL, "
            "corpus_version TEXT, status TEXT NOT NULL, "
            "started_at TIMESTAMPTZ NOT NULL DEFAULT now(), "
            "finished_at TIMESTAMPTZ DEFAULT now())",
            "CREATE TABLE {s}.vector_refs (run_id UUID NOT NULL, "
            "collection TEXT NOT NULL, point_id TEXT NOT NULL, "
            "PRIMARY KEY (collection, point_id))",
        ):
            conn.execute(sql.SQL(statement).format(s=sql.Identifier(schema)))
        for run_id in (kept, overwritten):
            conn.execute(
                sql.SQL(
                    "INSERT INTO {s}.runs (run_id, setup_id, template_id, status) "
                    "VALUES (%s, 'old', 't', 'complete')"
                ).format(s=sql.Identifier(schema)),
                (run_id,),
            )
        conn.execute(
            sql.SQL(
                "INSERT INTO {s}.vector_refs VALUES (%s, 'shared', 'p1'), "
                "(%s, 'shared', 'p2')"
            ).format(s=sql.Identifier(schema)),
            (kept, kept),
        )

    for _ in range(2):  # repeating the migration changes nothing
        with ProvenanceStore(dsn, schema) as upgraded:
            runs = {run.run_id: run for run in upgraded.list_runs()}

    assert (runs[kept].collection, runs[kept].points) == ("shared", 2)
    assert runs[overwritten].collection is None
    assert runs[kept].name is None and runs[kept].source is None


SAMPLE = Path(__file__).parents[1] / "data" / "sample"


def test_cli_run_lifecycle(
    postgres_settings: None,
    qdrant_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("COLUMNS", "300")
    monkeypatch.setattr("rag_lab.cli.get_embedder", lambda *_: FakeEmbedder(768))
    name = unique_id("cli")
    ingest = [
        "ingest",
        str(SAMPLE / "documents.jsonl"),
        "--template",
        "jsonl-documents",
        "--setup",
        "nomic-prefixed-naive-100-0",
        "--run-name",
        name,
    ]
    assert main(ingest) == 0
    run_id = capsys.readouterr().out.split("run_id: ")[1].split()[0]

    assert main(ingest) == 1
    assert "already in use" in capsys.readouterr().out

    assert main(["runs"]) == 0
    listing = capsys.readouterr().out
    assert name in listing and run_id in listing

    assert main(["query", "late chunking", "--run-name", name, "--top-k", "1"]) == 0
    assert run_id in capsys.readouterr().out
    questions = str(SAMPLE / "questions.jsonl")
    assert main(["evaluate", "--run-id", run_id, "--questions", questions]) == 0
    capsys.readouterr()

    questions_asked: list[str] = []

    def answer(reply: str) -> Callable[[str], str]:
        def ask(question: str) -> str:
            questions_asked.append(question)
            return reply

        return ask

    def no_input(_: str) -> str:
        raise EOFError

    for refusal in (answer("n"), answer(""), no_input):
        monkeypatch.setattr("builtins.input", refusal)
        assert main(["reset", "--run-name", name]) == 1
        assert "Reset cancelled" in capsys.readouterr().out
    assert "1 evaluations" in questions_asked[0]

    monkeypatch.setattr("builtins.input", answer("y"))
    assert main(["reset", "--run-name", name]) == 0
    capsys.readouterr()
    assert main(["query", "late chunking", "--run-id", run_id]) == 1
    assert "No run with id" in capsys.readouterr().out
    assert main(ingest) == 0  # the name can be used again


def test_invalid_name_creates_no_run(
    store: ProvenanceStore, capsys: pytest.CaptureFixture[str]
) -> None:
    before = len(store.list_runs())

    status = main(
        [
            "ingest",
            "missing.jsonl",
            "--template",
            "jsonl-documents",
            "--setup",
            "nomic-prefixed-naive-100-0",
            "--run-name",
            "Bad Name",
        ]
    )

    assert status == 1 and "Invalid run name" in capsys.readouterr().out
    assert len(store.list_runs()) == before


def test_failed_load_marks_the_run_failed(
    store: ProvenanceStore, tmp_path: Path, qdrant_url: str
) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"id": "a"}) + "\n", encoding="utf-8")
    name = unique_id("bad")

    status = main(
        [
            "ingest",
            str(path),
            "--template",
            "jsonl-documents",
            "--setup",
            "nomic-prefixed-naive-100-0",
            "--run-name",
            name,
        ]
    )

    assert status == 1
    (run,) = [r for r in store.list_runs() if r.name == name]
    assert run.status == "failed"


@pytest.mark.parametrize(
    "arguments",
    [
        ["query", "q"],
        ["query", "q", "--setup", "s", "--run-id", "i"],
        ["evaluate", "--questions", "q", "--run-id", "i", "--run-name", "n"],
        ["reset", "--setup", "nomic-prefixed-naive-100-0"],
        ["reset", "--run-id", "i", "--yes"],
        ["reset", "--all", "--run-id", "i"],
    ],
)
def test_run_selection_needs_exactly_one_option(arguments: list[str]) -> None:
    with pytest.raises(SystemExit, match="2"):
        main(arguments)


@pytest.mark.parametrize(
    "replies",
    [["n"], [""], ["y", ""], ["y", "yes"], ["y", "ALL"], ["all", "all"], ["y"]],
)
def test_reset_all_needs_both_confirmations(
    store: ProvenanceStore,
    qdrant_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    replies: list[str],
) -> None:
    run = indexed_run(store, QdrantIndex(qdrant_url))
    remaining = iter(replies)

    def ask(_: str) -> str:
        reply = next(remaining, None)
        if reply is None:
            raise EOFError
        return reply

    monkeypatch.setattr("builtins.input", ask)

    assert main(["reset", "--all"]) == 1

    assert "Reset cancelled" in capsys.readouterr().out
    assert store.get_run(run.run_id) is not None
    assert QdrantIndex(qdrant_url).exists(f"run-{run.run_id}")


def test_reset_all_deletes_every_run(
    postgres_settings: None,
    qdrant_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Its own schema, so "all" cannot touch runs that other tests rely on.
    schema = f"reset_{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("PROVENANCE_SCHEMA", schema)
    index = QdrantIndex(qdrant_url)
    with ProvenanceStore(get_settings().postgres_dsn, schema) as isolated:
        runs = [indexed_run(isolated, index), indexed_run(isolated, index)]
        failed = isolated.start_run(runs[0].setup_id, "t")
        isolated.finish_run(failed, "failed")
        isolated.save_evaluation(runs[0].run_id, "q", "sum", 5, {}, [])
        replies = iter(["y", "all"])
        monkeypatch.setattr("builtins.input", lambda _: next(replies))

        assert main(["reset", "--all"]) == 0

        assert "Deleted 3 runs, 4 points and 1 evaluations" in capsys.readouterr().out
        assert isolated.list_runs() == []
    assert not any(index.exists(f"run-{run.run_id}") for run in runs)

    assert main(["reset", "--all"]) == 0
    assert "No runs to delete" in capsys.readouterr().out
