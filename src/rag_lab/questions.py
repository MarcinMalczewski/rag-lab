"""Question-set templates. These are separate from document templates."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

import pyarrow.parquet as pq


@dataclass(frozen=True)
class QuestionSet:
    """One imported file: where it came from, its name, and its checksum.

    ``name`` is None when the link has no filename.

    >>> QuestionSet("abc", "data/q.jsonl", "q.jsonl").sha
    'abc'
    """

    sha: str
    link: str
    name: str | None


def question_set_checksum(value: str) -> str:
    """Return a lowercase checksum of at least 12 hexadecimal characters.

    Leading and trailing space is ignored. Upper case is accepted. A shorter
    value, or any character that is not hexadecimal, raises ValueError.

    >>> question_set_checksum(" 1C37956C5DC8 ")
    '1c37956c5dc8'
    """
    checksum = value.strip().lower()
    if len(checksum) < 12 or any(char not in "0123456789abcdef" for char in checksum):
        raise ValueError("Checksum must be at least 12 hexadecimal characters.")
    return checksum


def question_set_name(link: str) -> str | None:
    """Return the filename of a path or URL, or None when it has none.

    A URL query string is not part of the name. A path that ends in ``/``
    has no filename.

    >>> question_set_name("data/scifact/queries.parquet")
    'queries.parquet'
    >>> question_set_name("https://example.test/a/queries.parquet?x=1")
    'queries.parquet'
    >>> question_set_name("https://example.test/a/") is None
    True
    """
    path = urlparse(link).path if "://" in link else link
    name = Path(path).name
    if name in {"", ".", ".."}:
        return None
    return name


@dataclass(frozen=True)
class StoredQuestion:
    """One question in a stored set: an id and the question text.

    >>> StoredQuestion("a", "Why?").text
    'Why?'
    """

    question_id: str
    text: str


class QuestionTemplate(Protocol):
    """Adapter that converts one input format into stored questions."""

    @property
    def id(self) -> str:
        """Stable template ID used in `--template`."""
        ...

    @property
    def description(self) -> str:
        """One-line summary for CLI output."""
        ...

    def load(self, source: Path) -> list[StoredQuestion]:
        """Parse a source into questions or raise ValueError with the location."""
        ...


def _required_text(row: dict[str, Any], name: str, location: str) -> str:
    """Return a non-empty string field, unchanged.

    Rejects a missing value, a non-string, and a blank or whitespace-only string.

    >>> _required_text({"question": " Why? "}, "question", "row")
    ' Why? '
    """
    value = row.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: '{name}' must be a non-empty string")
    return value


def _present_field(row: dict[str, Any], names: tuple[str, ...], location: str) -> str:
    """Return the first present field among names.

    A present field that is blank or not a string is rejected. When none of
    the names is present, the error names the first one.

    >>> _present_field({"text": "Q"}, ("question", "text"), "row")
    'Q'
    """
    for name in names:
        if name in row:
            return _required_text(row, name, location)
    return _required_text(row, names[0], location)


def _present_column(columns: set[str], names: tuple[str, ...], source: Path) -> str:
    """Return the first column name that exists.

    Raises ValueError naming the first choice when none of them exist.

    >>> _present_column({"text"}, ("question", "text"), Path("q"))
    'text'
    """
    for name in names:
        if name in columns:
            return name
    raise ValueError(f"{source}: missing column '{names[0]}'")


def _collect(
    source: Path,
    rows: list[tuple[int, dict[str, Any]]],
    id_fields: tuple[str, ...],
    text_fields: tuple[str, ...],
) -> list[StoredQuestion]:
    """Build questions from numbered rows, rejecting duplicate ids and an empty set.

    >>> _collect(Path("q"), [(1, {"id": "a", "text": "Q"})], ("id",), ("text",))
    [StoredQuestion(question_id='a', text='Q')]
    """
    questions: list[StoredQuestion] = []
    seen: set[str] = set()
    for number, row in rows:
        location = f"{source}:{number}"
        question_id = _present_field(row, id_fields, location)
        text = _present_field(row, text_fields, location)
        if question_id in seen:
            raise ValueError(f"{location}: duplicate id '{question_id}'")
        seen.add(question_id)
        questions.append(StoredQuestion(question_id, text))
    if not questions:
        raise ValueError(f"{source}: no questions found")
    return questions


@dataclass(frozen=True)
class JsonlQuestionsTemplate:
    """One question per JSONL row. Other keys are ignored."""

    id: str = "jsonl-questions"
    description: str = "One question per JSONL row (id or _id, question or text)."
    id_fields: tuple[str, ...] = ("id", "_id")
    text_fields: tuple[str, ...] = ("question", "text")

    def load(self, source: Path) -> list[StoredQuestion]:
        """Load one question per JSON object.

        Blank lines are skipped. The question is `question` when that key is
        present, otherwise `text`. The id is `id` when present, otherwise `_id`.
        Raises ValueError for invalid JSON, a non-object, a bad id or question,
        a duplicate id, or no questions. Line numbers start at 1 and count
        blank lines.

        >>> JsonlQuestionsTemplate().text_fields
        ('question', 'text')
        """
        rows: list[tuple[int, dict[str, Any]]] = []
        with source.open(encoding="utf-8") as lines:
            for number, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                location = f"{source}:{number}"
                try:
                    row: Any = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"{location}: invalid JSON ({error.msg})"
                    ) from error
                if not isinstance(row, dict):
                    raise ValueError(f"{location}: expected a JSON object")
                rows.append((number, row))
        return _collect(source, rows, self.id_fields, self.text_fields)


@dataclass(frozen=True)
class ParquetQuestionsTemplate:
    """One question per parquet row. Other columns are ignored."""

    id: str = "parquet-questions"
    description: str = "One question per parquet row (id or _id, question or text)."
    id_fields: tuple[str, ...] = ("id", "_id")
    text_fields: tuple[str, ...] = ("question", "text")

    def load(self, source: Path) -> list[StoredQuestion]:
        """Load one question per parquet row.

        Uses the `question` column when it exists, otherwise `text`. Uses `id`
        when it exists, otherwise `_id`. Raises ValueError for a missing column,
        a blank or non-string id or question, a duplicate id, or a table with no
        rows. Row numbers start at 1.

        >>> ParquetQuestionsTemplate().text_fields
        ('question', 'text')
        """
        table = pq.read_table(source)
        columns = set(table.column_names)
        id_column = _present_column(columns, self.id_fields, source)
        text_column = _present_column(columns, self.text_fields, source)
        raw = table.select([id_column, text_column]).to_pylist()
        return _collect(
            source,
            [(number, row) for number, row in enumerate(raw, start=1)],
            (id_column,),
            (text_column,),
        )


QUESTION_TEMPLATES: dict[str, QuestionTemplate] = {
    template.id: template
    for template in (JsonlQuestionsTemplate(), ParquetQuestionsTemplate())
}


def get_question_template(template_id: str) -> QuestionTemplate:
    """Return a question template or raise ValueError for an unknown ID.

    >>> get_question_template("jsonl-questions").id
    'jsonl-questions'
    """
    try:
        return QUESTION_TEMPLATES[template_id]
    except KeyError as error:
        available = ", ".join(sorted(QUESTION_TEMPLATES))
        raise ValueError(
            f"Unknown template '{template_id}'. Available: {available}"
        ) from error


def list_question_templates() -> tuple[QuestionTemplate, ...]:
    """Return question templates in a stable order.

    >>> [template.id for template in list_question_templates()]
    ['jsonl-questions', 'parquet-questions']
    """
    return tuple(
        QUESTION_TEMPLATES[template_id] for template_id in sorted(QUESTION_TEMPLATES)
    )
