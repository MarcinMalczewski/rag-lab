from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from conftest import FakeEmbedder
from rag_lab.cli import build_parser, main
from rag_lab.embeddings import EmbeddingError
from rag_lab.provenance import ProvenanceStore
from rag_lab.questions import QuestionSet, StoredQuestion
from rag_lab.settings import get_settings
from rag_lab.templates import source_checksum
from rag_lab.vector_store import QdrantIndex


@pytest.fixture(autouse=True)
def wide_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep Rich from wrapping long paths and IDs that tests look for."""
    monkeypatch.setenv("COLUMNS", "300")


SAMPLE = str(Path(__file__).parents[1] / "data" / "sample" / "documents.jsonl")
QUESTIONS = str(Path(__file__).parents[1] / "data" / "sample" / "questions.jsonl")


@pytest.mark.parametrize(
    ("command", "arguments"),
    [
        ("setups", []),
        ("templates", []),
        (
            "ingest",
            [
                SAMPLE,
                "--template",
                "jsonl-documents",
                "--setup",
                "nomic-prefixed-naive-100-0",
            ],
        ),
        ("query", ["What is RAG?", "--setup", "nomic-prefixed-naive-100-0"]),
        (
            "evaluate",
            ["--setup", "nomic-prefixed-naive-100-0", "--questions", "q.jsonl"],
        ),
        ("status", []),
        ("reset", ["--run-id", "x"]),
        ("runs", []),
        ("ingest-questions", ["q.jsonl", "--template", "jsonl-questions"]),
        ("delete-question-set", ["a" * 12]),
        ("evaluations", []),
        ("compare", ["--eval-ids", "a", "b"]),
    ],
)
def test_allowed_commands_are_accepted(command: str, arguments: list[str]) -> None:
    parsed = build_parser().parse_args([command, *arguments])

    assert parsed.command == command


def test_unknown_command_is_rejected() -> None:
    with pytest.raises(SystemExit, match="2"):
        build_parser().parse_args(["unknown-command"])


def test_setups_command_lists_predefined_setups(capsys: object) -> None:
    assert main(["setups"]) == 0
    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "nomic-prefixed-naive-500-100" in output


def test_templates_command_lists_templates(capsys: object) -> None:
    assert main(["templates"]) == 0
    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "jsonl-documents" in output
    assert "parquet-documents" in output


def test_ingest_parquet_url_uses_cache(
    postgres_settings: None,
    qdrant_url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: object,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "corpus.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [{"_id": "doc-1", "text": "alpha beta", "title": "Alpha"}]
        ),
        path,
    )
    seen: dict[str, object] = {}

    def fake_resolve(source: str, **kwargs: object) -> Path:
        seen["source"] = source
        seen["max_age_days"] = kwargs["max_age_days"]
        return path

    monkeypatch.setattr("rag_lab.cli.resolve_source", fake_resolve)
    monkeypatch.setattr("rag_lab.cli.get_embedder", lambda *_: FakeEmbedder(768))
    url = "https://example.test/corpus.parquet"

    assert (
        main(
            [
                "ingest",
                url,
                "--template",
                "parquet-documents",
                "--setup",
                "nomic-prefixed-naive-100-0",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert url in output
    assert str(path) in output
    assert seen["source"] == url
    assert seen["max_age_days"] == get_settings().cache_max_age_days
    settings = get_settings()
    with ProvenanceStore(settings.postgres_dsn, settings.provenance_schema) as store:
        documents = store.load_documents(source_checksum(path))
    assert [(document.document_id, document.title) for document in documents] == [
        ("doc-1", "Alpha")
    ]
    with ProvenanceStore(settings.postgres_dsn, settings.provenance_schema) as store:
        run = store.latest_complete_run("nomic-prefixed-naive-100-0")
    assert run is not None and run.source == url
    assert run.collection == f"run-{run.run_id}"
    assert QdrantIndex(qdrant_url).count(run.collection) == run.points == 1


def test_ingest_stores_chunks_and_indexes_vectors(
    postgres_settings: None,
    qdrant_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: object,
) -> None:
    monkeypatch.setattr("rag_lab.cli.get_embedder", lambda *_: FakeEmbedder(768))
    arguments = ["ingest", SAMPLE, "--template", "jsonl-documents", "--setup"]

    assert main([*arguments, "nomic-prefixed-naive-100-0"]) == 0
    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "Stored 10 documents" in output
    assert "Chunked into" in output
    assert "Run finished with status complete." in output
    assert (
        main([*arguments, "nomic-prefixed-naive-100-0"]) == 0
    )  # re-ingest overwrites points
    assert (
        main([*arguments, "nomic-prefixed-naive-500-100"]) == 0
    )  # same corpus, other setup

    settings = get_settings()
    with ProvenanceStore(settings.postgres_dsn, settings.provenance_schema) as store:
        documents = store.load_documents(source_checksum(Path(SAMPLE)))
        runs = [
            store.latest_complete_run(setup)
            for setup in ("nomic-prefixed-naive-100-0", "nomic-prefixed-naive-500-100")
        ]
    assert len(documents) == 10
    index = QdrantIndex(qdrant_url)
    first, second = runs
    assert first is not None and second is not None
    assert first.collection is not None and second.collection is not None
    assert index.count(first.collection) == first.points > 10
    assert index.count(second.collection) == second.points == 10


def test_ingest_reports_embedding_failure(
    postgres_settings: None,
    qdrant_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: object,
) -> None:
    class Failing:
        def embed(
            self,
            texts: Sequence[str],
            *,
            on_progress: Callable[[int, int], None] | None = None,
        ) -> list[list[float]]:
            raise EmbeddingError("model missing")

        def embed_query(self, text: str) -> list[float]:
            raise EmbeddingError("model missing")

    monkeypatch.setattr("rag_lab.cli.get_embedder", lambda *_: Failing())

    status = main(
        [
            "ingest",
            SAMPLE,
            "--template",
            "jsonl-documents",
            "--setup",
            "nomic-prefixed-naive-500-100",
        ]
    )

    assert status == 1
    assert "run marked failed: model missing" in capsys.readouterr().out  # type: ignore[attr-defined]


def test_ingest_skips_embedding_for_unimplemented_chunking(
    postgres_settings: None, capsys: object
) -> None:
    status = main(
        [
            "ingest",
            SAMPLE,
            "--template",
            "jsonl-documents",
            "--setup",
            "late-chunking-v1",
        ]
    )

    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert status == 0
    assert "Chunking skipped" in output
    assert "documents_stored" in output


def test_query_returns_passages_after_ingest(
    postgres_settings: None,
    qdrant_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: object,
) -> None:
    monkeypatch.setattr("rag_lab.cli.get_embedder", lambda *_: FakeEmbedder(768))
    ingest = ["ingest", SAMPLE, "--template", "jsonl-documents", "--setup"]
    assert main([*ingest, "nomic-prefixed-naive-100-0"]) == 0
    capsys.readouterr()  # type: ignore[attr-defined]

    assert (
        main(
            [
                "query",
                "late chunking",
                "--setup",
                "nomic-prefixed-naive-100-0",
                "--top-k",
                "3",
            ]
        )
        == 0
    )

    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "1. score" in output and "3. score" in output and "4. score" not in output
    assert "doc-" in output


def test_query_reports_setup_without_complete_run(
    postgres_settings: None,
    qdrant_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: object,
) -> None:
    monkeypatch.setattr("rag_lab.cli.get_embedder", lambda *_: FakeEmbedder(384))

    assert main(["query", "anything", "--setup", "minilm-naive-500-100"]) == 1
    assert "no complete run" in capsys.readouterr().out  # type: ignore[attr-defined]


def test_evaluate_runs_and_saves_results(
    postgres_settings: None,
    qdrant_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: object,
) -> None:
    monkeypatch.setattr("rag_lab.cli.get_embedder", lambda *_: FakeEmbedder(768))
    ingest = ["ingest", SAMPLE, "--template", "jsonl-documents", "--setup"]
    assert main([*ingest, "nomic-prefixed-naive-100-0"]) == 0
    capsys.readouterr()  # type: ignore[attr-defined]

    status = main(
        ["evaluate", "--setup", "nomic-prefixed-naive-100-0", "--questions", QUESTIONS]
    )

    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert status == 0
    assert "sample-A1" in output and "no answer" in output
    assert "By group" in output and "Saved evaluation" in output
    settings = get_settings()
    with ProvenanceStore(settings.postgres_dsn, settings.provenance_schema) as store:
        run = store.latest_complete_run("nomic-prefixed-naive-100-0")
        assert run is not None
        (saved, *_) = store.list_evaluations(run.run_id)
    assert len(saved.details) == 25


def test_evaluate_reports_setup_without_complete_run(
    postgres_settings: None,
    qdrant_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: object,
) -> None:
    monkeypatch.setattr("rag_lab.cli.get_embedder", lambda *_: FakeEmbedder(384))

    status = main(
        ["evaluate", "--setup", "minilm-naive-500-100", "--questions", QUESTIONS]
    )

    assert status == 1
    assert "no complete run" in capsys.readouterr().out  # type: ignore[attr-defined]


def test_ingest_questions_rejects_a_bad_template(capsys: object) -> None:
    status = main(["ingest-questions", "q.jsonl", "--template", "jsonl-documents"])

    assert status == 1
    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "Source: q.jsonl" in output
    assert "Question import failed:" in output
    assert "Unknown template 'jsonl-documents'" in output


def test_ingest_questions_rejects_an_unsupported_url(capsys: object) -> None:
    status = main(
        [
            "ingest-questions",
            "ftp://example.test/q.jsonl",
            "--template",
            "jsonl-questions",
        ]
    )

    assert status == 1
    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "Question import failed:" in output
    assert "Unsupported URL scheme" in output


def test_ingest_questions_stores_a_set(
    postgres_settings: None, tmp_path: Path, capsys: object
) -> None:
    path = tmp_path / "questions.jsonl"
    path.write_text(
        '{"id": "b", "question": " second?", "group": "A"}\n'
        '{"id": "a", "question": "First?"}\n',
        encoding="utf-8",
    )
    settings = get_settings()
    with ProvenanceStore(settings.postgres_dsn, settings.provenance_schema) as store:
        runs_before = {run.run_id for run in store.list_runs()}

    status = main(["ingest-questions", str(path), "--template", "jsonl-questions"])
    output = capsys.readouterr().out  # type: ignore[attr-defined]
    version = source_checksum(path)

    assert status == 0
    assert f"Source: {path}" in output
    assert f"Question set (source checksum): {version[:12]}" in output
    assert "Stored 2 questions (2 new, 0 already stored)" in output
    with ProvenanceStore(settings.postgres_dsn, settings.provenance_schema) as store:
        assert store.get_question_set(version) == QuestionSet(
            version, str(path), path.name
        )
        assert store.load_question_set(version) == [
            StoredQuestion("a", "First?"),
            StoredQuestion("b", " second?"),
        ]
        assert {run.run_id for run in store.list_runs()} == runs_before

    status = main(["ingest-questions", str(path), "--template", "jsonl-questions"])
    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert status == 0
    assert "Stored 2 questions (0 new, 2 already stored)" in output


def _stored_set(sha: str, *, questions: int = 1) -> None:
    settings = get_settings()
    rows = [StoredQuestion(f"q{index}", "What?") for index in range(questions)]
    with ProvenanceStore(settings.postgres_dsn, settings.provenance_schema) as store:
        store.save_question_set(
            sha, "data/scifact/queries.parquet", "queries.parquet", rows
        )


def test_delete_question_set_removes_the_set_after_yes(
    postgres_settings: None, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    sha = "c0ffee" + "ab" * 29
    _stored_set(sha, questions=2)
    asked: list[str] = []

    def answer_yes(prompt: str) -> str:
        asked.append(prompt)
        return "y"

    monkeypatch.setattr("builtins.input", answer_yes)

    status = main(["delete-question-set", sha[:12]])
    output = capsys.readouterr().out  # type: ignore[attr-defined]

    assert status == 0
    # The question goes through input(), so it is the prompt, not printed output.
    assert asked == ["Permanently delete this question set and its 2 questions? [y/N] "]
    assert f"Question set {sha[:12]}" in output
    assert "name: queries.parquet" in output
    assert "link: data/scifact/queries.parquet" in output
    assert "questions: 2" in output
    assert f"Deleted question set {sha[:12]} and its 2 questions." in output
    settings = get_settings()
    with ProvenanceStore(settings.postgres_dsn, settings.provenance_schema) as store:
        assert store.get_question_set(sha) is None
        assert store.load_question_set(sha) == []


def test_delete_question_set_cancel_keeps_the_set(
    postgres_settings: None, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    sha = "decaf0" + "cd" * 29
    _stored_set(sha)
    monkeypatch.setattr("builtins.input", lambda _: "n")

    status = main(["delete-question-set", sha])
    output = capsys.readouterr().out  # type: ignore[attr-defined]

    assert status == 1
    assert "Delete cancelled." in output
    settings = get_settings()
    with ProvenanceStore(settings.postgres_dsn, settings.provenance_schema) as store:
        assert store.get_question_set(sha) is not None
        assert store.count_questions(sha) == 1


def test_delete_question_set_reports_a_missing_checksum(
    postgres_settings: None, capsys: object
) -> None:
    status = main(["delete-question-set", "0123456789ab"])
    output = capsys.readouterr().out  # type: ignore[attr-defined]

    assert status == 1
    assert "No question set matches '0123456789ab'" in output


def test_delete_question_set_reports_an_ambiguous_prefix(
    postgres_settings: None, capsys: object
) -> None:
    prefix = "bada55c0ffee"
    _stored_set(prefix + "a" * 52)
    _stored_set(prefix + "b" * 52)

    status = main(["delete-question-set", prefix])
    output = capsys.readouterr().out  # type: ignore[attr-defined]

    assert status == 1
    assert f"'{prefix}' matches more than one question set" in output
    settings = get_settings()
    with ProvenanceStore(settings.postgres_dsn, settings.provenance_schema) as store:
        assert store.get_question_set(prefix + "a" * 52) is not None
        assert store.get_question_set(prefix + "b" * 52) is not None


def test_delete_question_set_rejects_a_short_checksum(capsys: object) -> None:
    status = main(["delete-question-set", "abc"])
    output = capsys.readouterr().out  # type: ignore[attr-defined]

    assert status == 1
    assert "at least 12 hexadecimal characters" in output


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (
            ["evaluate", "--run-id", "x", "--questions", "no-such-file.jsonl"],
            "Evaluation failed:",
        ),
        (
            ["ingest-questions", "no-such-file.jsonl", "--template", "jsonl-questions"],
            "Question import failed:",
        ),
    ],
)
def test_a_missing_file_is_reported_without_a_traceback(
    arguments: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(arguments) == 1

    output = capsys.readouterr().out
    assert message in output and "no-such-file.jsonl" in output
