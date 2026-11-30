"""Minimal PostgreSQL provenance store for setups, runs, and vector references."""

import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Self

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from rag_lab.documents import Document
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
        definition = asdict(setup)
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
        top_k: int,
        summary: dict[str, Any],
        details: list[dict[str, Any]],
    ) -> str:
        """Record an evaluation of a run and return its ID."""
        row = self._conn.execute(
            self._q(
                "INSERT INTO {schema}.evaluations (run_id, questions_file, "
                "questions_checksum, top_k, summary, details) "
                "VALUES (%s, %s, %s, %s, %s, %s) RETURNING evaluation_id"
            ),
            (
                run_id,
                questions_file,
                questions_checksum,
                top_k,
                Jsonb(summary),
                Jsonb(details),
            ),
        ).fetchone()
        assert row is not None
        return str(row[0])

    def load_evaluations(self, run_id: str) -> list[dict[str, Any]]:
        """Return the evaluations of a run, oldest first."""
        rows = self._conn.execute(
            self._q(
                "SELECT evaluation_id, questions_file, top_k, summary, details "
                "FROM {schema}.evaluations WHERE run_id = %s ORDER BY created_at"
            ),
            (run_id,),
        ).fetchall()
        return [
            {
                "evaluation_id": str(i),
                "questions_file": f,
                "top_k": k,
                "summary": summary,
                "details": details,
            }
            for i, f, k, summary, details in rows
        ]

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
