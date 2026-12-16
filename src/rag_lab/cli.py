"""Command-line shell for RAG lab experiments."""

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeAlias

import psycopg

from rag_lab import output
from rag_lab.chunker import chunk_document
from rag_lab.chunks import Chunk
from rag_lab.comparison import comparison_warnings, select_evaluations
from rag_lab.documents import Document
from rag_lab.embeddings import EmbeddingError, get_embedder
from rag_lab.evaluation import evaluate_run, load_questions, result_details
from rag_lab.indexing import index_chunks
from rag_lab.provenance import ProvenanceStore, Run, RunStatus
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


def _open_store(settings: Settings) -> ProvenanceStore:
    return ProvenanceStore(settings.postgres_dsn, settings.provenance_schema)


def _open_index(settings: Settings) -> QdrantIndex:
    return QdrantIndex(settings.qdrant_url, settings.qdrant_api_key)


def _resolve(source: str, settings: Settings) -> Path:
    """Return a local file for a source, saying so when it was cached."""
    local = resolve_source(
        source,
        max_age_days=settings.cache_max_age_days,
        max_retries=settings.model_max_retries,
        timeout_seconds=settings.model_request_timeout_seconds,
    )
    if local != Path(source):
        output.success(f"Cached: {local}")
    return local


def _ingest(args: argparse.Namespace) -> int:
    setup = get_setup(args.setup)
    template = get_template(args.template)
    settings = get_settings()
    output.ingest_header(setup, template.id, args.source)
    output.muted(
        f"Connecting to PostgreSQL {settings.postgres_host}:{settings.postgres_port}"
        f"/{settings.postgres_db} (schema {settings.provenance_schema})..."
    )
    if args.run_name is not None:
        validate_run_name(args.run_name)
    with _open_store(settings) as store:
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
    return 0


def _ingest_questions(args: argparse.Namespace) -> int:
    """Store a question set from a local file or an http(s) URL.

    Does not start a run. Failures are reported by `main`.
    """
    settings = get_settings()
    output.info(f"Source: {args.source}")
    template = get_question_template(args.template)
    source = _resolve(args.source, settings)
    questions = template.load(source)
    version = source_checksum(source)
    with _open_store(settings) as store:
        existing = store.count_questions(version)
        store.save_question_set(
            version, args.source, question_set_name(args.source), questions
        )
    output.success(f"Question set (source checksum): {version[:12]}")
    new = len(questions) - existing
    output.success(
        f"Stored {len(questions)} questions ({new} new, {existing} already stored)"
    )
    return 0


def _delete_question_set(args: argparse.Namespace) -> int:
    """Delete one question set and its questions after a yes answer.

    The checksum is the 12 characters ``ingest-questions`` prints, or any
    longer prefix of that sha. Returns 1 when the answer is not yes.
    """
    checksum = question_set_checksum(args.checksum)
    with _open_store(get_settings()) as store:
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
    source = _resolve(args.source, settings)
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
        return RunStatus.DOCUMENTS_STORED
    chunks = [c for group in chunks_by_document.values() for c in group]
    output.success(f"Chunked into {len(chunks)} chunks (in memory)")
    if not chunks:
        return RunStatus.DOCUMENTS_STORED
    _index(setup, run_id, corpus_version, chunks, store, settings)
    return RunStatus.COMPLETE


def _abort_run(run_id: str, store: ProvenanceStore, settings: Settings) -> None:
    """Mark a run failed and drop whatever it had already indexed."""
    store.finish_run(run_id, RunStatus.FAILED)
    try:
        with _open_index(settings) as index:
            index.delete_collection(run_collection(run_id))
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
    with (
        _open_index(settings) as index,
        output.embedding_progress(len(chunks)) as on_progress,
    ):
        result = index_chunks(
            chunks,
            setup,
            run_id,
            corpus_version,
            embedder,
            index,
            on_progress=on_progress,
        )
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
    if args.setup is not None:
        get_setup(args.setup)
    settings = get_settings()
    output.query_header(args.query, args.top_k)
    with _open_store(settings) as store, _open_index(settings) as index:
        run = _select_run(args, store)
        embedder = get_embedder(settings, get_setup(run.setup_id).embedding)
        result = search_run(args.query, run, embedder, index, store, args.top_k)
    output.passages(result.passages)
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    if args.setup is not None:
        get_setup(args.setup)
    path = Path(args.questions)
    questions = load_questions(path)
    settings = get_settings()
    top_k = DEFAULT_TOP_K if args.top_k is None else args.top_k
    limit = output.limit_label(top_k, args.token_budget)
    output.info(f"Questions: {path} ({len(questions)} questions), limit {limit}")
    with _open_store(settings) as store, _open_index(settings) as index:
        run = _select_run(args, store)
        setup = get_setup(run.setup_id)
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
        evaluation_id = store.save_evaluation(
            report.run_id,
            str(path),
            source_checksum(path),
            report.top_k,
            report.summary,
            result_details(report),
            report.token_budget,
        )
    output.evaluation_report(report)
    output.success(f"Saved evaluation {evaluation_id}")
    return 0


def _evaluations(args: argparse.Namespace) -> int:
    with _open_store(get_settings()) as store:
        run_id = None
        if args.run_id is not None or args.run_name is not None:
            run_id = find_run(store, args.run_id, args.run_name).run_id
        found = store.list_evaluations(run_id)
    if not found:
        output.warning("No evaluations yet; use `raglab evaluate`.")
        return 0
    output.evaluations_list(found)
    return 0


def _compare(args: argparse.Namespace) -> int:
    with _open_store(get_settings()) as store:
        selected = select_evaluations(store, args.eval_ids)
    output.evaluations_table(selected)
    output.comparison_table(selected)
    for message in comparison_warnings(selected):
        output.warning(message)
    return 0


def _runs(_: argparse.Namespace) -> int:
    with _open_store(get_settings()) as store:
        output.runs_table(store.list_runs())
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
    with _open_index(settings) as index:
        for deleted, run in enumerate(runs):
            try:
                reset_run(run, index, store)
            except Exception as error:
                output.error(
                    f"Reset stopped after {deleted} of {len(runs)} runs: {error}"
                )
                return 1
    output.success(f"Deleted {summary}.")
    return 0


def _reset_one(run: Run, store: ProvenanceStore, settings: Settings) -> int:
    """Delete one run after a yes answer."""
    output.selected_run(run)
    evaluations = store.count_evaluations(run.run_id)
    if not _confirmed(
        f"Permanently delete this {run.status} run, its {run.points} points "
        f"and {evaluations} evaluations?"
    ):
        output.warning("Reset cancelled.")
        return 1
    with _open_index(settings) as index:
        reset_run(run, index, store)
    output.success(f"Run {run.run_id} and its evaluations deleted.")
    return 0


def _reset(args: argparse.Namespace) -> int:
    settings = get_settings()
    with _open_store(settings) as store:
        if args.all:
            return _reset_all(store, settings)
        run = find_run(store, args.run_id, args.run_name)
        return _reset_one(run, store, settings)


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


Commands: TypeAlias = "argparse._SubParsersAction[argparse.ArgumentParser]"


def _command(
    commands: Commands,
    name: str,
    handler: Callable[[argparse.Namespace], int],
    help: str,
    *,
    failure: str = "Command",
    allow_abbrev: bool = True,
) -> argparse.ArgumentParser:
    """Add a subcommand; `failure` names it in the error message `main` prints."""
    parser = commands.add_parser(name, help=help, allow_abbrev=allow_abbrev)
    parser.set_defaults(handler=handler, failure=failure)
    return parser


def _add_ingest_commands(commands: Commands) -> None:
    ingest = _command(
        commands, "ingest", _ingest, "Ingest source data.", failure="Ingest"
    )
    ingest.add_argument("source")
    ingest.add_argument("--template", required=True)
    ingest.add_argument("--setup", required=True)
    ingest.add_argument("--run-name", help="Unique name for this run.")
    ingest.add_argument(
        "--verbose", action="store_true", help="List every loaded document."
    )

    questions = _command(
        commands,
        "ingest-questions",
        _ingest_questions,
        "Store a set of questions.",
        failure="Question import",
    )
    questions.add_argument("source")
    questions.add_argument("--template", required=True)

    delete = _command(
        commands,
        "delete-question-set",
        _delete_question_set,
        "Delete one question set and its questions.",
        failure="Delete",
    )
    delete.add_argument(
        "checksum",
        help="Checksum printed by ingest-questions, or a longer prefix.",
    )


def _add_search_commands(commands: Commands) -> None:
    query = _command(
        commands, "query", _query, "Query an indexed run.", failure="Query"
    )
    query.add_argument("query")
    _add_run_selection(query, setup=True)
    query.add_argument("--top-k", type=int, default=5)

    evaluate = _command(
        commands,
        "evaluate",
        _evaluate,
        "Evaluate retrieval against labelled questions.",
        failure="Evaluation",
    )
    _add_run_selection(evaluate, setup=True)
    evaluate.add_argument("--questions", required=True)
    limits = evaluate.add_mutually_exclusive_group()
    # No argparse default: it would hide "--top-k 5" given with a budget.
    limits.add_argument("--top-k", type=_positive, help="Results per question.")
    limits.add_argument(
        "--token-budget",
        type=_positive,
        help="Tokens of retrieved text per question, instead of --top-k.",
    )


def _add_evaluation_commands(commands: Commands) -> None:
    evaluations = _command(
        commands,
        "evaluations",
        _evaluations,
        "List saved evaluations.",
        failure="Listing",
    )
    run_filter = evaluations.add_mutually_exclusive_group()
    run_filter.add_argument("--run-id", help="Only this run's evaluations.")
    run_filter.add_argument("--run-name", help="Only this run's evaluations.")

    compare = _command(
        commands,
        "compare",
        _compare,
        "Compare saved evaluations side by side.",
        failure="Comparison",
        # Otherwise "--eval-id" would pass as "--eval-ids" and keep one value.
        allow_abbrev=False,
    )
    compare.add_argument(
        "--eval-ids",
        nargs="+",
        required=True,
        metavar="ID",
        help="Two or more evaluation IDs, full or their start.",
    )


def _add_run_commands(commands: Commands) -> None:
    _command(commands, "runs", _runs, "List ingest runs.")
    _command(commands, "status", _not_implemented, "Show index status.")
    reset = _command(
        commands, "reset", _reset, "Permanently delete runs.", failure="Reset"
    )
    group = _add_run_selection(reset, setup=False)
    group.add_argument("--all", action="store_true", help="Delete every run.")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser without executing commands."""
    parser = argparse.ArgumentParser(prog="raglab")
    commands = parser.add_subparsers(dest="command", required=True)
    _command(commands, "setups", _print_setups, "List predefined setups.")
    _command(commands, "templates", _print_templates, "List ingestion templates.")
    _add_ingest_commands(commands)
    _add_search_commands(commands)
    _add_evaluation_commands(commands)
    _add_run_commands(commands)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run a CLI command and return its exit status.

    Expected failures of any command are reported here, in one place.
    """
    args = build_parser().parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.handler
    try:
        return handler(args)
    except psycopg.OperationalError as error:
        output.error(f"Cannot reach PostgreSQL (is ./start.sh running?): {error}")
    except (ValueError, EmbeddingError, OSError) as error:
        output.error(f"{args.failure} failed: {error}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
