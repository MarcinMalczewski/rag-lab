"""Minimal PostgreSQL provenance store for setups, runs, and vector references."""

import re
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Self

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from rag_lab.documents import Document
from rag_lab.questions import QuestionSet, StoredQuestion, question_set_checksum
from rag_lab.setups import Setup

_TABLES = """
CREATE TABLE IF NOT EXISTS {schema}.setups (
    setup_id TEXT PRIMARY KEY,
    definition JSONB NOT NULL,
    registered_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS {schema}.documents (
    corpus_version TEXT NOT NULL,
    document_id TEXT NOT NULL,
    title TEXT,
    text TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{{}}',
    PRIMARY KEY (corpus_version, document_id)
);
CREATE TABLE IF NOT EXISTS {schema}.question_sets (
    sha TEXT PRIMARY KEY,
    link TEXT NOT NULL,
    name TEXT
);
CREATE TABLE IF NOT EXISTS {schema}.questions (
    question_set_sha TEXT NOT NULL REFERENCES {schema}.question_sets(sha)
        ON DELETE CASCADE,
    question_id TEXT NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (question_set_sha, question_id)
);
CREATE TABLE IF NOT EXISTS {schema}.runs (
    run_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    setup_id TEXT NOT NULL REFERENCES {schema}.setups(setup_id),
    template_id TEXT NOT NULL,
    corpus_version TEXT,
    status TEXT NOT NULL DEFAULT 'running',
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS {schema}.evaluations (
    evaluation_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id UUID NOT NULL REFERENCES {schema}.runs(run_id),
    questions_file TEXT NOT NULL,
    questions_checksum TEXT NOT NULL,
    top_k INTEGER NOT NULL,
    summary JSONB NOT NULL,
    details JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS {schema}.vector_refs (
    run_id UUID NOT NULL REFERENCES {schema}.runs(run_id),
    collection TEXT NOT NULL,
    point_id TEXT NOT NULL,
    PRIMARY KEY (collection, point_id)
);
"""

# Brings tables created by earlier versions up to date; safe to repeat.
_MIGRATIONS = """
ALTER TABLE {schema}.runs
    ADD COLUMN IF NOT EXISTS name TEXT,
    ADD COLUMN IF NOT EXISTS source TEXT,
    ADD COLUMN IF NOT EXISTS collection TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS runs_active_name
    ON {schema}.runs (name) WHERE status <> 'failed';
ALTER TABLE {schema}.evaluations
    ADD COLUMN IF NOT EXISTS token_budget INTEGER,
    ALTER COLUMN top_k DROP NOT NULL;
UPDATE {schema}.runs AS r SET collection = v.collection
    FROM (SELECT DISTINCT run_id, collection FROM {schema}.vector_refs) AS v
    WHERE r.run_id = v.run_id AND r.collection IS NULL;
"""

_SELECT_RUNS = (
    "SELECT r.run_id, r.name, r.setup_id, r.template_id, r.corpus_version, "
    "r.source, r.collection, r.status, r.started_at, "
    "(SELECT count(*) FROM {schema}.vector_refs v WHERE v.run_id = r.run_id) "
    "FROM {schema}.runs r "
)


@dataclass(frozen=True)
class Run:
    """One ingest: what was loaded, how, and where its vectors are."""

    run_id: str
    name: str | None
    setup_id: str
    template_id: str
    corpus_version: str | None
    source: str | None
    collection: str | None
    status: str
    started_at: datetime
    points: int


# At least four characters of a UUID; excludes LIKE wildcards.
_ID_PREFIX = re.compile(r"[0-9a-fA-F-]{4,36}")

_SELECT_EVALUATIONS = (
    "SELECT e.evaluation_id, e.run_id, r.name, r.setup_id, r.corpus_version, "
    "e.questions_file, e.questions_checksum, e.top_k, e.summary, e.details, "
    "e.created_at, e.token_budget "
    "FROM {schema}.evaluations e JOIN {schema}.runs r ON r.run_id = e.run_id "
)


@dataclass(frozen=True)
class Evaluation:
    """A saved evaluation together with what identifies its run."""

    evaluation_id: str
    run_id: str
    run_name: str | None
    setup_id: str
    corpus_version: str | None
    questions_file: str
    questions_checksum: str
    top_k: int | None
    summary: dict[str, Any]
    details: list[dict[str, Any]]
    created_at: datetime
    token_budget: int | None = None


def _definition(setup: Setup) -> dict[str, Any]:
    """The stored form of a setup.

    Empty prefixes are left out, so definitions saved before prefixes existed
    still match; prefixes that are set are recorded.
    """
    definition = asdict(setup)
    embedding = definition["embedding"]
    for key in ("query_prefix", "document_prefix"):
        if not embedding[key]:
            del embedding[key]
    return definition


class ProvenanceStore:
    """Records which setups, runs, and Qdrant points exist."""

    def __init__(self, dsn: str, schema: str = "rag") -> None:
        self._schema = sql.Identifier(schema)
        self._conn = psycopg.connect(dsn, autocommit=True)
        self._conn.execute(
            sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(self._schema)
        )
        self._conn.execute(sql.SQL(_TABLES).format(schema=self._schema))
        self._conn.execute(sql.SQL(_MIGRATIONS).format(schema=self._schema))

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def _q(self, query: str) -> sql.Composed:
        return sql.SQL(query).format(schema=self._schema)

    def register_setup(self, setup: Setup) -> None:
        """Store a setup definition; reject a changed definition for the same ID."""
        definition = _definition(setup)
        self._conn.execute(
            self._q(
                "INSERT INTO {schema}.setups (setup_id, definition) "
                "VALUES (%s, %s) ON CONFLICT DO NOTHING"
            ),
            (setup.id, Jsonb(definition)),
        )
        row = self._conn.execute(
            self._q("SELECT definition FROM {schema}.setups WHERE setup_id = %s"),
            (setup.id,),
        ).fetchone()
        if row is None or row[0] != definition:
            raise ValueError(f"Setup '{setup.id}' is immutable and has changed.")

    def save_documents(self, corpus_version: str, documents: list[Document]) -> None:
        """Store normalized documents; a corpus version is immutable, so re-saving
        the same version leaves existing rows untouched."""
        with self._conn.cursor() as cursor:
            cursor.executemany(
                self._q(
                    "INSERT INTO {schema}.documents "
                    "(corpus_version, document_id, title, text, metadata) "
                    "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING"
                ),
                [
                    (
                        corpus_version,
                        document.document_id,
                        document.title,
                        document.text,
                        Jsonb(document.metadata),
                    )
                    for document in documents
                ],
            )

    def save_question_set(
        self,
        sha: str,
        link: str,
        name: str | None,
        questions: list[StoredQuestion],
    ) -> None:
        """Store a question set and its questions.

        Re-saving the same checksum leaves the stored link, name, and question
        text untouched. A different checksum is a different set.
        """
        with self._conn.cursor() as cursor:
            cursor.execute(
                self._q(
                    "INSERT INTO {schema}.question_sets (sha, link, name) "
                    "VALUES (%s, %s, %s) ON CONFLICT DO NOTHING"
                ),
                (sha, link, name),
            )
            cursor.executemany(
                self._q(
                    "INSERT INTO {schema}.questions "
                    "(question_set_sha, question_id, text) "
                    "VALUES (%s, %s, %s) ON CONFLICT DO NOTHING"
                ),
                [(sha, question.question_id, question.text) for question in questions],
            )

    def get_question_set(self, sha: str) -> QuestionSet | None:
        """Return one question set, or None when that checksum is not stored."""
        row = self._conn.execute(
            self._q(
                "SELECT sha, link, name FROM {schema}.question_sets WHERE sha = %s"
            ),
            (sha,),
        ).fetchone()
        if row is None:
            return None
        return QuestionSet(str(row[0]), str(row[1]), row[2])

    def find_question_set(self, checksum: str) -> QuestionSet:
        """Return the one set whose sha starts with this checksum.

        The checksum must be at least 12 hexadecimal characters. Upper case
        is matched as lower case. Raises ValueError when the checksum is
        invalid, no set matches, or more than one set matches.
        """
        normalized = question_set_checksum(checksum)
        rows = self._conn.execute(
            self._q(
                "SELECT sha, link, name FROM {schema}.question_sets "
                "WHERE starts_with(sha, %s) ORDER BY sha"
            ),
            (normalized,),
        ).fetchall()
        if not rows:
            raise ValueError(f"No question set matches '{checksum}'.")
        if len(rows) > 1:
            raise ValueError(f"'{checksum}' matches more than one question set.")
        sha, link, name = rows[0]
        return QuestionSet(str(sha), str(link), name if name is None else str(name))

    def delete_question_set(self, sha: str) -> None:
        """Delete a question set and every question that belongs to it.

        Does nothing when the checksum is not stored.
        """
        self._conn.execute(
            self._q("DELETE FROM {schema}.question_sets WHERE sha = %s"),
            (sha,),
        )

    def count_questions(self, sha: str) -> int:
        """Return how many questions are stored for one set.

        Returns 0 when the checksum has no rows.
        """
        row = self._conn.execute(
            self._q(
                "SELECT count(*) FROM {schema}.questions WHERE question_set_sha = %s"
            ),
            (sha,),
        ).fetchone()
        assert row is not None
        return int(row[0])

    def load_question_set(self, sha: str) -> list[StoredQuestion]:
        """Return the questions of one set ordered by question ID.

        Returns an empty list when the checksum has no rows.
        """
        rows = self._conn.execute(
            self._q(
                "SELECT question_id, text FROM {schema}.questions "
                "WHERE question_set_sha = %s ORDER BY question_id"
            ),
            (sha,),
        ).fetchall()
        return [
            StoredQuestion(str(question_id), str(text)) for question_id, text in rows
        ]

    def count_documents(self, corpus_version: str) -> int:
        row = self._conn.execute(
            self._q(
                "SELECT count(*) FROM {schema}.documents WHERE corpus_version = %s"
            ),
            (corpus_version,),
        ).fetchone()
        assert row is not None
        return int(row[0])

    def load_documents(self, corpus_version: str) -> list[Document]:
        """Return the documents of a corpus version ordered by document ID."""
        rows = self._conn.execute(
            self._q(
                "SELECT document_id, text, title, metadata FROM {schema}.documents "
                "WHERE corpus_version = %s ORDER BY document_id"
            ),
            (corpus_version,),
        ).fetchall()
        return [Document(str(i), str(t), title, meta) for i, t, title, meta in rows]

    def start_run(
        self,
        setup_id: str,
        template_id: str,
        corpus_version: str | None = None,
        *,
        name: str | None = None,
        source: str | None = None,
    ) -> str:
        """Create a running run for a registered setup and return its ID.

        Raises ValueError when the name belongs to a run that has not failed.
        """
        try:
            row = self._conn.execute(
                self._q(
                    "INSERT INTO {schema}.runs "
                    "(setup_id, template_id, corpus_version, name, source) "
                    "VALUES (%s, %s, %s, %s, %s) RETURNING run_id"
                ),
                (setup_id, template_id, corpus_version, name, source),
            ).fetchone()
        except psycopg.errors.UniqueViolation as error:
            raise ValueError(f"Run name '{name}' is already in use.") from error
        assert row is not None
        return str(row[0])

    def set_corpus_version(self, run_id: str, corpus_version: str) -> None:
        self._conn.execute(
            self._q("UPDATE {schema}.runs SET corpus_version = %s WHERE run_id = %s"),
            (corpus_version, run_id),
        )

    def finish_run(self, run_id: str, status: str = "complete") -> None:
        self._conn.execute(
            self._q(
                "UPDATE {schema}.runs SET status = %s, finished_at = now() "
                "WHERE run_id = %s"
            ),
            (status, run_id),
        )

    def _runs(self, clause: str, parameters: tuple[str, ...] = ()) -> list[Run]:
        rows = self._conn.execute(self._q(_SELECT_RUNS + clause), parameters).fetchall()
        return [
            Run(str(row[0]), *row[1:9], points=int(row[9]))  # type: ignore[misc]
            for row in rows
        ]

    def list_runs(self) -> list[Run]:
        """Return every run, oldest first."""
        return self._runs("ORDER BY r.started_at")

    def get_run(self, run_id: str) -> Run | None:
        try:
            uuid.UUID(run_id)
        except ValueError:
            return None
        runs = self._runs("WHERE r.run_id = %s", (run_id,))
        return runs[0] if runs else None

    def get_run_by_name(self, name: str) -> Run | None:
        """Return the run holding a name: the one that has not failed."""
        runs = self._runs("WHERE r.name = %s AND r.status <> 'failed'", (name,))
        return runs[0] if runs else None

    def latest_complete_run(self, setup_id: str) -> Run | None:
        """Return the newest complete run of a setup that still has vectors."""
        runs = self._runs(
            "WHERE r.setup_id = %s AND r.status = 'complete' "
            "AND r.collection IS NOT NULL ORDER BY r.finished_at DESC LIMIT 1",
            (setup_id,),
        )
        return runs[0] if runs else None

    def count_evaluations(self, run_id: str) -> int:
        row = self._conn.execute(
            self._q("SELECT count(*) FROM {schema}.evaluations WHERE run_id = %s"),
            (run_id,),
        ).fetchone()
        assert row is not None
        return int(row[0])

    def delete_run(self, run_id: str) -> None:
        """Delete a run with its evaluations and point records.

        Documents stay: other runs of the same corpus share them.
        """
        with self._conn.transaction():
            for table in ("vector_refs", "evaluations", "runs"):
                self._conn.execute(
                    sql.SQL("DELETE FROM {}.{} WHERE run_id = %s").format(
                        self._schema, sql.Identifier(table)
                    ),
                    (run_id,),
                )

    def get_documents(
        self, corpus_version: str, document_ids: list[str]
    ) -> dict[str, Document]:
        """Return the requested documents of a corpus version keyed by ID."""
        rows = self._conn.execute(
            self._q(
                "SELECT document_id, text, title, metadata FROM {schema}.documents "
                "WHERE corpus_version = %s AND document_id = ANY(%s)"
            ),
            (corpus_version, document_ids),
        ).fetchall()
        return {str(i): Document(str(i), str(t), title, m) for i, t, title, m in rows}

    def save_evaluation(
        self,
        run_id: str,
        questions_file: str,
        questions_checksum: str,
        top_k: int | None,
        summary: dict[str, Any],
        details: list[dict[str, Any]],
        token_budget: int | None = None,
    ) -> str:
        """Record an evaluation of a run and return its ID."""
        row = self._conn.execute(
            self._q(
                "INSERT INTO {schema}.evaluations (run_id, questions_file, "
                "questions_checksum, top_k, summary, details, token_budget) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING evaluation_id"
            ),
            (
                run_id,
                questions_file,
                questions_checksum,
                top_k,
                Jsonb(summary),
                Jsonb(details),
                token_budget,
            ),
        ).fetchone()
        assert row is not None
        return str(row[0])

    def _evaluations(
        self, clause: str, parameters: tuple[str, ...] = ()
    ) -> list[Evaluation]:
        rows = self._conn.execute(
            self._q(_SELECT_EVALUATIONS + clause), parameters
        ).fetchall()
        return [Evaluation(str(row[0]), str(row[1]), *row[2:]) for row in rows]

    def list_evaluations(self, run_id: str | None = None) -> list[Evaluation]:
        """Return all evaluations, or those of one run, oldest first."""
        if run_id is None:
            return self._evaluations("ORDER BY e.created_at")
        return self._evaluations("WHERE e.run_id = %s ORDER BY e.created_at", (run_id,))

    def find_evaluations(self, id_prefix: str) -> list[Evaluation]:
        """Return the evaluations whose ID starts with the given text."""
        if not _ID_PREFIX.fullmatch(id_prefix):
            return []
        return self._evaluations(
            "WHERE e.evaluation_id::text LIKE %s ORDER BY e.created_at",
            (f"{id_prefix.lower()}%",),
        )

    def run_status(self, run_id: str) -> str:
        row = self._conn.execute(
            self._q("SELECT status FROM {schema}.runs WHERE run_id = %s"),
            (run_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown run '{run_id}'.")
        return str(row[0])

    def add_vector_refs(
        self, run_id: str, collection: str, point_ids: list[str]
    ) -> None:
        """Record a run's points and the collection that holds them."""
        self._conn.execute(
            self._q("UPDATE {schema}.runs SET collection = %s WHERE run_id = %s"),
            (collection, run_id),
        )
        with self._conn.cursor() as cursor:
            cursor.executemany(
                self._q(
                    "INSERT INTO {schema}.vector_refs VALUES (%s, %s, %s) "
                    "ON CONFLICT (collection, point_id) "
                    "DO UPDATE SET run_id = EXCLUDED.run_id"
                ),
                [(run_id, collection, point_id) for point_id in point_ids],
            )

    def vector_refs(self, setup_id: str) -> list[tuple[str, str]]:
        """Return (collection, point_id) pairs for a setup, e.g. for reset."""
        rows = self._conn.execute(
            self._q(
                "SELECT v.collection, v.point_id FROM {schema}.vector_refs v "
                "JOIN {schema}.runs r ON r.run_id = v.run_id "
                "WHERE r.setup_id = %s ORDER BY v.collection, v.point_id"
            ),
            (setup_id,),
        ).fetchall()
        return [(str(c), str(p)) for c, p in rows]
