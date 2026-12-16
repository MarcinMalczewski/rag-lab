"""Command-line shell for RAG lab experiments."""

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import psycopg

from rag_lab import output
from rag_lab.chunker import chunk_document
from rag_lab.chunks import Chunk
from rag_lab.comparison import comparison_warnings, select_evaluations
from rag_lab.documents import Document
from rag_lab.embeddings import EmbeddingError, get_embedder
from rag_lab.evaluation import evaluate_run, load_questions, result_details
from rag_lab.indexing import index_chunks
from rag_lab.provenance import ProvenanceStore, Run
from rag_lab.questions import (
    get_question_template,
    question_set_checksum,
    question_set_name,
)
from rag_lab.retrieval import search_run
from rag_lab.runs import find_run, reset_run, searchable_run, validate_run_name
from rag_lab.settings import Settings, get_settings
from rag_lab.setups import Setup, get_setup, list_setups
from rag_lab.sources import resolve_source
from rag_lab.templates import (
    IngestionTemplate,
    get_template,
    list_templates,
    source_checksum,
)
from rag_lab.vector_store import QdrantIndex, run_collection

DEFAULT_TOP_K = 5


def _print_setups(_: argparse.Namespace) -> int:
    output.setups_table(list_setups())
    return 0


def _print_templates(_: argparse.Namespace) -> int:
    output.templates_table(list_templates())
    return 0


def _chunk_all(documents: list[Document], setup: Setup) -> dict[str, list[Chunk]]:
    return {d.document_id: chunk_document(d, setup) for d in documents}


def _ingest(args: argparse.Namespace) -> int:
    try:
        setup = get_setup(args.setup)
    except ValueError as error:
        output.error(f"Ingest failed: {error}")
        return 1
    template = get_template(args.template)
    settings = get_settings()
    output.ingest_header(setup, template.id, args.source)
    output.muted(
        f"Connecting to PostgreSQL {settings.postgres_host}:{settings.postgres_port}"
        f"/{settings.postgres_db} (schema {settings.provenance_schema})..."
    )
    try:
        if args.run_name is not None:
            validate_run_name(args.run_name)
        with ProvenanceStore(
            settings.postgres_dsn, settings.provenance_schema
        ) as store:
            store.register_setup(setup)
            output.success(f"Registered setup {setup.id}")
            run_id = store.start_run(
                setup.id, template.id, name=args.run_name, source=args.source
            )
            output.success(f"Started run {run_id}")
            try:
                status = _fill_run(args, setup, template, run_id, store, settings)
            except (Exception, KeyboardInterrupt) as error:
                _abort_run(run_id, store, settings)
                reason = str(error) or type(error).__name__
                output.error(f"Ingest failed, run marked failed: {reason}")
                return 1
            store.finish_run(run_id, status)
            output.success(f"Run finished with status {status}.")
            output.info(f"run_id: {run_id}")
    except psycopg.OperationalError as error:
        output.error(f"Cannot reach PostgreSQL (is ./start.sh running?): {error}")
        return 1
    except ValueError as error:
        output.error(f"Ingest failed: {error}")
        return 1
    return 0


def _ingest_questions(args: argparse.Namespace) -> int:
    """Store a question set from a local file or an http(s) URL.

    Returns 0 after the set is saved. Returns 1 when the template, the file,
    the download, or PostgreSQL fails. Does not start a run.
    """
    settings = get_settings()
    output.info(f"Source: {args.source}")
    try:
        template = get_question_template(args.template)
        source = resolve_source(
            args.source,
            max_age_days=settings.cache_max_age_days,
            max_retries=settings.model_max_retries,
            timeout_seconds=settings.model_request_timeout_seconds,
        )
        if source != Path(args.source):
            output.success(f"Cached: {source}")
        questions = template.load(source)
        version = source_checksum(source)
        with ProvenanceStore(
            settings.postgres_dsn, settings.provenance_schema
        ) as store:
            existing = store.count_questions(version)
            store.save_question_set(
                version, args.source, question_set_name(args.source), questions
            )
        output.success(f"Question set (source checksum): {version[:12]}")
        new = len(questions) - existing
        output.success(
            f"Stored {len(questions)} questions ({new} new, {existing} already stored)"
        )
    except psycopg.OperationalError as error:
        output.error(f"Cannot reach PostgreSQL (is ./start.sh running?): {error}")
        return 1
    except ValueError as error:
        output.error(f"Question import failed: {error}")
        return 1
    return 0


def _delete_question_set(args: argparse.Namespace) -> int:
    """Delete one question set and its questions after a yes answer.

    The checksum is the 12 characters ``ingest-questions`` prints, or any
    longer prefix of that sha. Returns 0 after the delete. Returns 1 when
    the answer is not yes, the checksum is not 12 or more hex characters,
    no set matches, or more than one set matches.
    """
    try:
        checksum = question_set_checksum(args.checksum)
    except ValueError as error:
        output.error(f"Delete failed: {error}")
        return 1
    settings = get_settings()
    try:
        with ProvenanceStore(
            settings.postgres_dsn, settings.provenance_schema
        ) as store:
            question_set = store.find_question_set(checksum)
            count = store.count_questions(question_set.sha)
            output.info(f"Question set {question_set.sha[:12]}")
            output.info(f"name: {question_set.name or '-'}")
            output.info(f"link: {question_set.link}")
            output.info(f"questions: {count}")
            if not _confirmed(
                f"Permanently delete this question set and its {count} questions?"
            ):
                output.warning("Delete cancelled.")
                return 1
            store.delete_question_set(question_set.sha)
    except psycopg.OperationalError as error:
        output.error(f"Cannot reach PostgreSQL (is ./start.sh running?): {error}")
        return 1
    except ValueError as error:
        output.error(f"Delete failed: {error}")
        return 1
    output.success(
        f"Deleted question set {question_set.sha[:12]} and its {count} questions."
    )
    return 0


def _fill_run(
    args: argparse.Namespace,
    setup: Setup,
    template: IngestionTemplate,
    run_id: str,
    store: ProvenanceStore,
    settings: Settings,
) -> str:
    """Load, store, chunk and index the source; return the run's final status."""
    source = resolve_source(
        args.source,
        max_age_days=settings.cache_max_age_days,
        max_retries=settings.model_max_retries,
        timeout_seconds=settings.model_request_timeout_seconds,
    )
    if source != Path(args.source):
        output.success(f"Cached: {source}")

    documents = template.load(source)
    chunks_by_document: dict[str, list[Chunk]] | None
    chunk_note = ""
    try:
        chunks_by_document = _chunk_all(documents, setup)
    except NotImplementedError as error:
        chunks_by_document = None
        chunk_note = f"Chunking skipped: {error}"
    words = sum(len(document.text.split()) for document in documents)
    output.success(f"Loaded {len(documents)} documents ({words} words)")
    if args.verbose:
        output.documents_table(documents, chunks_by_document)
    corpus_version = source_checksum(source)
    store.set_corpus_version(run_id, corpus_version)
    output.success(f"Corpus version (source checksum): {corpus_version[:12]}")

    existing = store.count_documents(corpus_version)
    store.save_documents(corpus_version, documents)
    output.success(
        f"Stored {len(documents)} documents "
        f"({len(documents) - existing} new, {existing} already stored)"
    )
    if chunks_by_document is None:
        output.warning(chunk_note)
        return "documents_stored"
    chunks = [c for group in chunks_by_document.values() for c in group]
    output.success(f"Chunked into {len(chunks)} chunks (in memory)")
    if not chunks:
        return "documents_stored"
    _index(setup, run_id, corpus_version, chunks, store, settings)
    return "complete"


def _abort_run(run_id: str, store: ProvenanceStore, settings: Settings) -> None:
    """Mark a run failed and drop whatever it had already indexed."""
    store.finish_run(run_id, "failed")
    try:
        index = QdrantIndex(settings.qdrant_url, settings.qdrant_api_key)
        try:
            index.delete_collection(run_collection(run_id))
        finally:
            index.close()
    except Exception as error:
        output.warning(f"Could not drop the partial collection: {error}")


def _index(
    setup: Setup,
    run_id: str,
    corpus_version: str,
    chunks: list[Chunk],
    store: ProvenanceStore,
    settings: Settings,
) -> None:
    profile = setup.embedding
    embedder = get_embedder(settings, profile)
    output.muted(
        f"Embedding {len(chunks)} chunks with {profile.provider}/{profile.model} "
        f"(batch size {settings.embedding_batch_size})..."
    )
    index = QdrantIndex(settings.qdrant_url, settings.qdrant_api_key)
    try:
        with output.embedding_progress(len(chunks)) as on_progress:
            result = index_chunks(
                chunks,
                setup,
                run_id,
                corpus_version,
                embedder,
                index,
                on_progress=on_progress,
            )
    finally:
        index.close()
    state = "created" if result.created_collection else "existing"
    output.success(
        f"Qdrant collection {result.collection} ({state}, "
        f"{result.dimensions} dimensions)"
    )
    store.add_vector_refs(run_id, result.collection, result.point_ids)
    output.success(
        f"Indexed {len(result.point_ids)} points; verified in Qdrant and "
        "recorded in PostgreSQL"
    )


def _select_run(args: argparse.Namespace, store: ProvenanceStore) -> Run:
    run = searchable_run(
        store, run_id=args.run_id, run_name=args.run_name, setup_id=args.setup
    )
    output.selected_run(run)
    return run


def _query(args: argparse.Namespace) -> int:
    settings = get_settings()
    output.query_header(args.query, args.top_k)
    try:
        with ProvenanceStore(
            settings.postgres_dsn, settings.provenance_schema
        ) as store:
            if args.setup is not None:
                get_setup(args.setup)
            run = _select_run(args, store)
            embedder = get_embedder(settings, get_setup(run.setup_id).embedding)
            index = QdrantIndex(settings.qdrant_url, settings.qdrant_api_key)
            try:
                result = search_run(args.query, run, embedder, index, store, args.top_k)
            finally:
                index.close()
    except psycopg.OperationalError as error:
        output.error(f"Cannot reach PostgreSQL (is ./start.sh running?): {error}")
        return 1
    except (ValueError, EmbeddingError) as error:
        output.error(f"Query failed: {error}")
        return 1
    output.passages(result.passages)
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    path = Path(args.questions)
    questions = load_questions(path)
    settings = get_settings()
    top_k = DEFAULT_TOP_K if args.top_k is None else args.top_k
    limit = output.limit_label(top_k, args.token_budget)
    output.info(f"Questions: {path} ({len(questions)} questions), limit {limit}")
    try:
        with ProvenanceStore(
            settings.postgres_dsn, settings.provenance_schema
        ) as store:
            if args.setup is not None:
                get_setup(args.setup)
            run = _select_run(args, store)
            setup = get_setup(run.setup_id)
            index = QdrantIndex(settings.qdrant_url, settings.qdrant_api_key)
            try:
                report = evaluate_run(
                    questions,
                    run,
                    setup,
                    get_embedder(settings, setup.embedding),
                    index,
                    store,
                    top_k,
                    args.token_budget,
                )
            finally:
                index.close()
            evaluation_id = store.save_evaluation(
                report.run_id,
                str(path),
                source_checksum(path),
                report.top_k,
                report.summary,
                result_details(report),
                report.token_budget,
            )
    except psycopg.OperationalError as error:
        output.error(f"Cannot reach PostgreSQL (is ./start.sh running?): {error}")
        return 1
    except (ValueError, EmbeddingError) as error:
        output.error(f"Evaluation failed: {error}")
        return 1
    output.evaluation_report(report)
    output.success(f"Saved evaluation {evaluation_id}")
    return 0


def _evaluations(args: argparse.Namespace) -> int:
    settings = get_settings()
    try:
        with ProvenanceStore(
            settings.postgres_dsn, settings.provenance_schema
        ) as store:
            run_id = None
            if args.run_id is not None or args.run_name is not None:
                run_id = find_run(store, args.run_id, args.run_name).run_id
            found = store.list_evaluations(run_id)
    except psycopg.OperationalError as error:
        output.error(f"Cannot reach PostgreSQL (is ./start.sh running?): {error}")
        return 1
    except ValueError as error:
        output.error(str(error))
        return 1
    if not found:
        output.warning("No evaluations yet; use `raglab evaluate`.")
        return 0
    output.evaluations_list(found)
    return 0


def _compare(args: argparse.Namespace) -> int:
    settings = get_settings()
    try:
        with ProvenanceStore(
            settings.postgres_dsn, settings.provenance_schema
        ) as store:
            selected = select_evaluations(store, args.eval_ids)
    except psycopg.OperationalError as error:
        output.error(f"Cannot reach PostgreSQL (is ./start.sh running?): {error}")
        return 1
    except ValueError as error:
        output.error(f"Comparison failed: {error}")
        return 1
    output.evaluations_table(selected)
    output.comparison_table(selected)
    for message in comparison_warnings(selected):
        output.warning(message)
    return 0


def _runs(_: argparse.Namespace) -> int:
    settings = get_settings()
    try:
        with ProvenanceStore(
            settings.postgres_dsn, settings.provenance_schema
        ) as store:
            output.runs_table(store.list_runs())
    except psycopg.OperationalError as error:
        output.error(f"Cannot reach PostgreSQL (is ./start.sh running?): {error}")
        return 1
    return 0


def _answer(prompt: str) -> str:
    """The user's reply, or nothing when there is no input."""
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def _confirmed(question: str) -> bool:
    return _answer(f"{question} [y/N] ").lower() in {"y", "yes"}


def _typed(word: str, prompt: str) -> bool:
    return _answer(prompt) == word


def _reset_all(store: ProvenanceStore, settings: Settings) -> int:
    """Delete every run after a yes/no question and then typing "all"."""
    runs = store.list_runs()
    if not runs:
        output.warning("No runs to delete.")
        return 0
    output.runs_table(runs)
    points = sum(run.points for run in runs)
    evaluations = sum(store.count_evaluations(run.run_id) for run in runs)
    summary = f"{len(runs)} runs, {points} points and {evaluations} evaluations"
    if not (
        _confirmed(f"Permanently delete ALL {summary}?")
        and _typed("all", 'This cannot be undone. Type "all" to confirm: ')
    ):
        output.warning("Reset cancelled.")
        return 1
    index = QdrantIndex(settings.qdrant_url, settings.qdrant_api_key)
    deleted = 0
    try:
        for run in runs:
            reset_run(run, index, store)
            deleted += 1
    except Exception as error:
        output.error(f"Reset stopped after {deleted} of {len(runs)} runs: {error}")
        return 1
    finally:
        index.close()
    output.success(f"Deleted {summary}.")
    return 0


def _reset(args: argparse.Namespace) -> int:
    settings = get_settings()
    try:
        with ProvenanceStore(
            settings.postgres_dsn, settings.provenance_schema
        ) as store:
            if args.all:
                return _reset_all(store, settings)
            run = find_run(store, args.run_id, args.run_name)
            output.selected_run(run)
            evaluations = store.count_evaluations(run.run_id)
            if not _confirmed(
                f"Permanently delete this {run.status} run, its {run.points} points "
                f"and {evaluations} evaluations?"
            ):
                output.warning("Reset cancelled.")
                return 1
            index = QdrantIndex(settings.qdrant_url, settings.qdrant_api_key)
            try:
                reset_run(run, index, store)
            finally:
                index.close()
    except psycopg.OperationalError as error:
        output.error(f"Cannot reach PostgreSQL (is ./start.sh running?): {error}")
        return 1
    except ValueError as error:
        output.error(f"Reset failed: {error}")
        return 1
    output.success(f"Run {run.run_id} and its evaluations deleted.")
    return 0


def _not_implemented(args: argparse.Namespace) -> int:
    output.warning(f"{args.command} is not implemented yet.")
    return 0


def _add_run_selection(
    parser: argparse.ArgumentParser, *, setup: bool
) -> argparse._MutuallyExclusiveGroup:
    """Require exactly one way of naming a run; return the group of options."""
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-id", help="Run ID printed by ingest.")
    group.add_argument("--run-name", help="Name given with ingest --run-name.")
    if setup:
        group.add_argument("--setup", help="Use this setup's latest complete run.")
    return group


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser without executing commands."""
    parser = argparse.ArgumentParser(prog="raglab")
    commands = parser.add_subparsers(dest="command", required=True)

    setups_parser = commands.add_parser("setups", help="List predefined setups.")
    setups_parser.set_defaults(handler=_print_setups)

    templates_parser = commands.add_parser(
        "templates", help="List ingestion templates."
    )
    templates_parser.set_defaults(handler=_print_templates)

    ingest_parser = commands.add_parser("ingest", help="Ingest source data.")
    ingest_parser.add_argument("source")
    ingest_parser.add_argument("--template", required=True)
    ingest_parser.add_argument("--setup", required=True)
    ingest_parser.add_argument("--run-name", help="Unique name for this run.")
    ingest_parser.add_argument(
        "--verbose", action="store_true", help="List every loaded document."
    )
    ingest_parser.set_defaults(handler=_ingest)

    questions_parser = commands.add_parser(
        "ingest-questions", help="Store a set of questions."
    )
    questions_parser.add_argument("source")
    questions_parser.add_argument("--template", required=True)
    questions_parser.set_defaults(handler=_ingest_questions)

    delete_questions_parser = commands.add_parser(
        "delete-question-set",
        help="Delete one question set and its questions.",
    )
    delete_questions_parser.add_argument(
        "checksum",
        help="Checksum printed by ingest-questions, or a longer prefix.",
    )
    delete_questions_parser.set_defaults(handler=_delete_question_set)

    query_parser = commands.add_parser("query", help="Query an indexed run.")
    query_parser.add_argument("query")
    _add_run_selection(query_parser, setup=True)
    query_parser.add_argument("--top-k", type=int, default=5)
    query_parser.set_defaults(handler=_query)

    evaluate_parser = commands.add_parser(
        "evaluate", help="Evaluate retrieval against labelled questions."
    )
    _add_run_selection(evaluate_parser, setup=True)
    evaluate_parser.add_argument("--questions", required=True)
    limits = evaluate_parser.add_mutually_exclusive_group()
    # No argparse default: it would hide "--top-k 5" given with a budget.
    limits.add_argument("--top-k", type=_positive, help="Results per question.")
    limits.add_argument(
        "--token-budget",
        type=_positive,
        help="Tokens of retrieved text per question, instead of --top-k.",
    )
    evaluate_parser.set_defaults(handler=_evaluate)

    evaluations_parser = commands.add_parser(
        "evaluations", help="List saved evaluations."
    )
    run_filter = evaluations_parser.add_mutually_exclusive_group()
    run_filter.add_argument("--run-id", help="Only this run's evaluations.")
    run_filter.add_argument("--run-name", help="Only this run's evaluations.")
    evaluations_parser.set_defaults(handler=_evaluations)

    compare_parser = commands.add_parser(
        "compare",
        help="Compare saved evaluations side by side.",
        # Otherwise "--eval-id" would pass as "--eval-ids" and keep one value.
        allow_abbrev=False,
    )
    compare_parser.add_argument(
        "--eval-ids",
        nargs="+",
        required=True,
        metavar="ID",
        help="Two or more evaluation IDs, full or their start.",
    )
    compare_parser.set_defaults(handler=_compare)

    runs_parser = commands.add_parser("runs", help="List ingest runs.")
    runs_parser.set_defaults(handler=_runs)

    status_parser = commands.add_parser("status", help="Show index status.")
    status_parser.set_defaults(handler=_not_implemented)

    reset_parser = commands.add_parser("reset", help="Permanently delete runs.")
    reset_group = _add_run_selection(reset_parser, setup=False)
    reset_group.add_argument("--all", action="store_true", help="Delete every run.")
    reset_parser.set_defaults(handler=_reset)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run a CLI command and return its exit status."""
    args = build_parser().parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.handler
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
