"""Question-set templates load id and text, and nothing else."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rag_lab.questions import (
    JsonlQuestionsTemplate,
    ParquetQuestionsTemplate,
    StoredQuestion,
    get_question_template,
    list_question_templates,
)
from rag_lab.templates import get_template, list_templates

SAMPLE = Path(__file__).parents[1] / "data" / "sample" / "questions.jsonl"


def write(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "questions.jsonl"
    path.write_text(content, encoding="utf-8")
    return path


def write_parquet(
    path: Path, rows: list[dict[str, object]], schema: pa.Schema | None = None
) -> Path:
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
    return path


def test_question_templates_are_separate_from_document_templates() -> None:
    assert [template.id for template in list_question_templates()] == [
        "jsonl-questions",
        "parquet-questions",
    ]
    assert get_question_template("jsonl-questions").id == "jsonl-questions"
    assert "jsonl-questions" not in [template.id for template in list_templates()]
    with pytest.raises(ValueError, match="Unknown template 'nope'"):
        get_question_template("nope")
    with pytest.raises(ValueError, match="Unknown template 'jsonl-questions'"):
        get_template("jsonl-questions")


def test_sample_file_loads_questions_without_labels() -> None:
    questions = get_question_template("jsonl-questions").load(SAMPLE)

    assert len(questions) == 25
    assert questions[0].question_id == "sample-A1"
    assert questions[0].text.startswith("What are the two stages")
    assert not hasattr(questions[0], "relevant")
    assert not hasattr(questions[0], "group")


def test_jsonl_keeps_surrounding_spaces_and_ignores_extra_fields(
    tmp_path: Path,
) -> None:
    path = write(
        tmp_path,
        '{"id": "a", "question": " hello ", "group": "A", "relevant": []}\n',
    )

    (question,) = JsonlQuestionsTemplate().load(path)

    assert (question.question_id, question.text) == ("a", " hello ")


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("not json\n", r":1: invalid JSON"),
        ('{"id": "a", "question": "q"}\n[1]\n', r":2: expected a JSON object"),
        ('{"id": "a"}\n', r":1: 'question' must be a non-empty string"),
        (
            '{"id": "a", "question": " "}\n',
            r":1: 'question' must be a non-empty string",
        ),
        ('{"id": 1, "question": "q"}\n', r":1: 'id' must be a non-empty string"),
        (
            '\n{"id": "a", "question": "q"}\n{"id": "a", "question": "other"}\n',
            r":3: duplicate id 'a'",
        ),
        ("\n", r"no questions found"),
    ],
)
def test_invalid_jsonl_reports_location(
    tmp_path: Path, content: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        JsonlQuestionsTemplate().load(write(tmp_path, content))


def test_text_column_is_the_question_when_question_is_absent(tmp_path: Path) -> None:
    jsonl = write(tmp_path, '{"id": "a", "text": " hello "}\n')
    parquet = write_parquet(
        tmp_path / "queries.parquet",
        [{"_id": "0", "title": "", "text": "A claim."}],
    )

    assert JsonlQuestionsTemplate().load(jsonl) == [StoredQuestion("a", " hello ")]
    assert ParquetQuestionsTemplate().load(parquet) == [StoredQuestion("0", "A claim.")]


def test_question_field_wins_when_text_is_also_present(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        '{"id": "a", "question": "from question", "text": "from text"}\n',
    )

    assert JsonlQuestionsTemplate().load(path) == [StoredQuestion("a", "from question")]


def test_parquet_rows_become_questions(tmp_path: Path) -> None:
    path = write_parquet(
        tmp_path / "questions.parquet",
        [
            {"id": "b", "question": "Second?", "group": "A"},
            {"id": "a", "question": "First?", "group": "B"},
        ],
    )

    questions = ParquetQuestionsTemplate().load(path)

    assert [(q.question_id, q.text) for q in questions] == [
        ("b", "Second?"),
        ("a", "First?"),
    ]


@pytest.mark.parametrize(
    ("rows", "schema", "message"),
    [
        (
            [
                {"id": "a", "question": "q"},
                {"id": "a", "question": "other"},
            ],
            None,
            r":2: duplicate id 'a'",
        ),
        (
            [{"id": "a"}],
            pa.schema([("id", pa.string())]),
            r"missing column 'question'",
        ),
        (
            [],
            pa.schema([("id", pa.string()), ("question", pa.string())]),
            r"no questions found",
        ),
        ([{"id": 1, "question": "q"}], None, r":1: 'id' must be a non-empty string"),
        (
            [{"id": None, "question": "q"}],
            pa.schema([("id", pa.string()), ("question", pa.string())]),
            r":1: 'id' must be a non-empty string",
        ),
        (
            [{"id": "a", "question": "  "}],
            None,
            r":1: 'question' must be a non-empty string",
        ),
    ],
)
def test_invalid_parquet_reports_location(
    tmp_path: Path,
    rows: list[dict[str, object]],
    schema: pa.Schema | None,
    message: str,
) -> None:
    path = write_parquet(tmp_path / "questions.parquet", rows, schema)

    with pytest.raises(ValueError, match=message):
        ParquetQuestionsTemplate().load(path)
