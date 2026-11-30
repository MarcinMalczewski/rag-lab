import pytest

from rag_lab import output, theme
from rag_lab.documents import Document
from rag_lab.retrieval import Passage


@pytest.mark.parametrize(
    "bands", [theme.DEFAULT_SCORE_BANDS, *theme.SCORE_BANDS.values()]
)
def test_score_bands_are_descending_and_cover_zero(bands: theme.ScoreBands) -> None:
    minimums = [minimum for minimum, _ in bands]

    assert minimums == sorted(minimums, reverse=True)
    assert minimums[-1] == 0.0


@pytest.mark.parametrize(
    ("value", "style"),
    [(1.0, "green"), (0.8, "green"), (0.79, "yellow"), (0.5, "yellow"), (0.0, "red")],
)
def test_default_score_ranges(value: float, style: str) -> None:
    assert theme.score_style("ndcg", value) == style


def test_a_metric_can_have_its_own_ranges(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(theme.SCORE_BANDS, "recall", ((0.6, "blue"), (0.0, "magenta")))

    assert theme.score_style("recall", 0.6) == "blue"
    assert theme.score_style("recall", 0.59) == "magenta"
    assert theme.score_style("ndcg", 0.6) == "yellow"


def test_unrated_metrics_are_muted() -> None:
    assert theme.score_style("precision", 1.0) == theme.STYLES["muted"]


def test_brackets_in_external_text_are_printed_literally(
    capsys: pytest.CaptureFixture[str],
) -> None:
    output.passages(
        [Passage(1, 0.5, "c", "d", "[red]Title", "text [/nope]", 0, 12, {})]
    )
    output.documents_table([Document("[b]id", "x", "[/]")], None)
    output.error("bad [/thing]")

    printed = capsys.readouterr().out
    for literal in ("[red]Title", "[/nope]", "[b]id", "[/]", "[/thing]"):
        assert literal in printed


def test_progress_prints_lines_when_not_a_terminal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with output.embedding_progress(4) as on_progress:
        on_progress(2, 4)
        on_progress(4, 4)

    printed = capsys.readouterr().out
    assert "Embedded 2/4 chunks" in printed and "Embedded 4/4 chunks" in printed


def test_result_tables_number_their_rows(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("COLUMNS", "200")

    output.documents_table([Document("first", "x"), Document("second", "y")], None)

    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["1", "first"] in [row[:2] for row in rows]
    assert ["2", "second"] in [row[:2] for row in rows]
