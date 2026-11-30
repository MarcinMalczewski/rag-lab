"""Everything the CLI prints. Colors and score ranges come from `theme`."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.text import Text

from rag_lab.chunks import Chunk
from rag_lab.documents import Document
from rag_lab.evaluation import EvaluationReport, QuestionResult
from rag_lab.provenance import Run
from rag_lab.retrieval import Passage
from rag_lab.setups import Setup
from rag_lab.templates import IngestionTemplate
from rag_lab.theme import STYLES, score_style

PREVIEW_CHARS = 300

# Column heading and metric key, in display order.
_GROUP_COLUMNS = (
    ("Recall", "recall"),
    ("Precision", "precision"),
    ("Hit", "hit_rate"),
    ("MRR", "mrr"),
    ("nDCG", "ndcg"),
)


def _console() -> Console:
    # Created per use so the current stdout and terminal width are respected.
    return Console(highlight=False)


def _line(symbol: str, style: str, message: str) -> None:
    # Text objects keep "[...]" in messages from being read as Rich markup.
    text = Text.assemble((symbol, STYLES[style]), " ", message)
    _console().print(text, soft_wrap=True)


def info(message: str) -> None:
    _console().print(Text(message), soft_wrap=True)


def muted(message: str) -> None:
    _console().print(Text(message, style=STYLES["muted"]), soft_wrap=True)


def success(message: str) -> None:
    _line("✓", "success", message)


def warning(message: str) -> None:
    _line("!", "warning", message)


def error(message: str) -> None:
    _line("✗", "error", message)


def _table(title: str | None = None) -> Table:
    return Table(
        title=title,
        title_style=STYLES["title"],
        header_style=STYLES["title"],
        box=box.SIMPLE_HEAD,
    )


def _numbered_table(title: str | None = None) -> Table:
    """A table whose first column numbers the rows; add rows with `_add_row`."""
    table = _table(title)
    table.add_column("#", justify="right", style=STYLES["muted"], no_wrap=True)
    return table


def _add_row(table: Table, *cells: str | Text) -> None:
    table.add_row(str(table.row_count + 1), *cells)


def _panel(body: Text, title: str) -> Panel:
    return Panel(
        body,
        title=Text(title, style=STYLES["title"]),
        title_align="left",
        border_style=STYLES["border"],
        box=box.ROUNDED,
    )


def setups_table(setups: Sequence[Setup]) -> None:
    table = _numbered_table()
    table.add_column("Setup", no_wrap=True)
    for heading in ("Chunk", "Overlap"):
        table.add_column(heading, justify="right")
    table.add_column("Provider")
    table.add_column("Model", overflow="fold")
    table.add_column("Dims", justify="right")
    for setup in setups:
        numbers = (
            setup.chunking.chunk_size_tokens,
            setup.chunking.chunk_overlap_tokens,
        )
        size, overlap = ("-" if n is None else str(n) for n in numbers)
        _add_row(
            table,
            setup.id,
            size,
            overlap,
            setup.embedding.provider,
            setup.embedding.model,
            str(setup.embedding.dimensions or "-"),
        )
    _console().print(table)


def templates_table(templates: Sequence[IngestionTemplate]) -> None:
    table = _numbered_table()
    table.add_column("Template", no_wrap=True)
    table.add_column("Description")
    for template in templates:
        _add_row(table, template.id, Text(template.description))
    _console().print(table)


def runs_table(runs: Sequence[Run]) -> None:
    if not runs:
        warning("No runs yet; use `raglab ingest`.")
        return
    table = _numbered_table()
    table.add_column("Name")
    table.add_column("Run ID", no_wrap=True)
    table.add_column("Setup")
    table.add_column("Source", overflow="fold")
    table.add_column("Status")
    table.add_column("Started")
    table.add_column("Points", justify="right")
    for run in runs:
        status = run.status
        if status == "complete" and run.collection is None:
            status = "unavailable"
        style = {"complete": "success", "failed": "error"}.get(status, "muted")
        _add_row(
            table,
            Text(run.name or "-"),
            run.run_id,
            run.setup_id,
            Text(run.source or "-"),
            Text(status, style=STYLES[style]),
            f"{run.started_at:%Y-%m-%d %H:%M}",
            str(run.points),
        )
    _console().print(table)


def selected_run(run: Run) -> None:
    name = f" '{run.name}'" if run.name else ""
    muted(
        f"Run {run.run_id}{name}, setup {run.setup_id}, "
        f"corpus {(run.corpus_version or '-')[:12]}, "
        f"collection {run.collection or '-'}"
    )


def ingest_header(setup: Setup, template_id: str, source: str) -> None:
    chunking, embedding = setup.chunking, setup.embedding
    body = Text(
        f"Setup     {setup.id} ({chunking.strategy}, "
        f"size {chunking.chunk_size_tokens}, "
        f"overlap {chunking.chunk_overlap_tokens}, {setup.retrieval_mode})\n"
        f"Embedding {embedding.id}: {embedding.provider}/{embedding.model}, "
        f"{embedding.dimensions} dims\n"
        f"Template  {template_id}\n"
        f"Source    {source}"
    )
    _console().print(_panel(body, "Ingest"))


def documents_table(
    documents: Sequence[Document], chunks: dict[str, list[Chunk]] | None
) -> None:
    table = _numbered_table()
    table.add_column("Document", no_wrap=True)
    table.add_column("Title")
    table.add_column("Words", justify="right")
    table.add_column("Chunks", justify="right")
    for document in documents:
        _add_row(
            table,
            Text(document.document_id),
            Text(document.title or "-"),
            str(len(document.text.split())),
            str(len(chunks[document.document_id])) if chunks else "-",
        )
    _console().print(table)


@contextmanager
def embedding_progress(total: int) -> Iterator[Callable[[int, int], None]]:
    """Yield an `on_progress(done, total)` callback.

    A terminal gets a progress bar; redirected output gets one line per batch.
    """
    console = _console()
    if not console.is_terminal:
        yield lambda done, all_: info(f"Embedded {done}/{all_} chunks")
        return
    with Progress(
        TextColumn("  Embedding"),
        BarColumn(complete_style=STYLES["progress"]),
        MofNCompleteColumn(),
        TextColumn("chunks"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("embedding", total=total)
        yield lambda done, all_: progress.update(task, completed=done, total=all_)


def query_header(query: str, top_k: int) -> None:
    info(f"Query: {query!r} (top {top_k})")


def passages(items: Sequence[Passage]) -> None:
    if not items:
        warning("No results.")
    for passage in items:
        preview = " ".join(passage.text.split())
        if len(preview) > PREVIEW_CHARS:
            preview = preview[:PREVIEW_CHARS] + "..."
        body = Text.assemble((passage.title or "-", "bold"), "\n", preview)
        heading = (
            f"{passage.rank}. score {passage.score:.4f}  {passage.document_id}  "
            f"[chars {passage.start_char}-{passage.end_char}]"
        )
        _console().print(_panel(body, heading))


def _score(metric: str, value: float | None) -> Text:
    if value is None:
        return Text("-", style=STYLES["muted"])
    return Text(f"{value:.2f}", style=score_style(metric, value))


def _question_row(result: QuestionResult) -> list[Text]:
    name = Text(result.question_id)
    if not result.answerable:
        top = "-" if result.top_score is None else f"{result.top_score:.2f}"
        muted_style = STYLES["muted"]
        return [
            name,
            Text("no answer", style=muted_style),
            Text(""),
            Text(""),
            Text(f"top {top}", style=muted_style),
        ]
    rank = result.first_relevant_rank
    return [
        name,
        _score("recall", result.recall),
        _score("precision", result.precision),
        Text(str(rank)) if rank else Text("-", style=STYLES["error"]),
        _score("ndcg", result.ndcg),
    ]


def evaluation_report(report: EvaluationReport) -> None:
    """Print per-question scores, group and overall scores, and top scores."""
    questions = _numbered_table("Per question")
    questions.add_column("Question", no_wrap=True)
    for heading in ("Recall", "Precision", "1st rank", "nDCG"):
        questions.add_column(heading, justify="right")
    for result in report.results:
        _add_row(questions, *_question_row(result))

    groups = _table("By group")
    groups.add_column("Group", no_wrap=True)
    groups.add_column("n", justify="right")
    for heading, _ in _GROUP_COLUMNS:
        groups.add_column(heading, justify="right")

    def add(name: str, metrics: dict[str, Any]) -> None:
        scores = [_score(key, metrics[key]) for _, key in _GROUP_COLUMNS]
        groups.add_row(Text(name), str(metrics["questions"]), *scores)

    summary = report.summary
    for name, metrics in summary["groups"].items():
        add(name, metrics)
    if summary["overall"]:
        groups.add_section()
        add("all", summary["overall"])

    console = _console()
    console.print(questions)
    console.print(groups)
    answerable, no_answer = (
        "-" if value is None else f"{value:.2f}"
        for value in (
            summary["mean_top_score_answerable"],
            summary["mean_top_score_no_answer"],
        )
    )
    info(f"Mean top score: answerable {answerable}, no-answer {no_answer}.")
