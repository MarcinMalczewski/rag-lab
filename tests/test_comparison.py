import dataclasses
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from conftest import unique_id
from rag_lab.cli import main
from rag_lab.comparison import comparison_warnings, select_evaluations
from rag_lab.provenance import Evaluation, ProvenanceStore
from rag_lab.settings import get_settings
from rag_lab.setups import get_setup

METRICS: dict[str, Any] = {
    "questions": 3,
    "recall": 0.5,
    "precision": 0.2,
    "hit_rate": 1.0,
    "mrr": 0.75,
    "ndcg": 0.6,
    "retrieved_tokens": 480.0,
}


@pytest.fixture
def store(
    postgres_settings: None, monkeypatch: pytest.MonkeyPatch
) -> Iterator[ProvenanceStore]:
    # An own schema, so listing "all" evaluations shows only this test's.
    schema = f"cmp_{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("PROVENANCE_SCHEMA", schema)
    monkeypatch.setenv("COLUMNS", "200")
    with ProvenanceStore(get_settings().postgres_dsn, schema) as store:
        yield store


def saved(
    store: ProvenanceStore,
    *,
    name: str | None = None,
    corpus: str = "c",
    checksum: str = "q",
    top_k: int = 5,
    summary: dict[str, Any] | None = None,
) -> str:
    setup = dataclasses.replace(
        get_setup("nomic-prefixed-naive-100-0"), id=unique_id("s")
    )
    store.register_setup(setup)
    run_id = store.start_run(setup.id, "t", corpus, name=name)
    return store.save_evaluation(
        run_id,
        "data/sample/questions.jsonl",
        checksum,
        top_k,
        summary or {"overall": METRICS, "groups": {"A": METRICS}},
        [],
    )


def found(store: ProvenanceStore, *ids: str) -> list[Evaluation]:
    return select_evaluations(store, ids)


def test_evaluations_carry_their_run_and_filter_by_it(
    store: ProvenanceStore,
) -> None:
    first, second = saved(store, name="one"), saved(store)

    everything = store.list_evaluations()

    assert [e.evaluation_id for e in everything] == [first, second]
    assert (everything[0].run_name, everything[0].corpus_version) == ("one", "c")
    only = store.list_evaluations(everything[1].run_id)
    assert [e.evaluation_id for e in only] == [second]


def test_selection_keeps_order_and_needs_two_different_ids(
    store: ProvenanceStore,
) -> None:
    first, second = saved(store), saved(store)

    assert [e.evaluation_id for e in found(store, second, first)] == [second, first]
    with pytest.raises(ValueError, match="at least two"):
        found(store, first, first)


def test_ids_can_be_shortened(store: ProvenanceStore) -> None:
    first, second = saved(store), saved(store)

    selected = found(store, first[:8], second[:8].upper())

    assert [e.evaluation_id for e in selected] == [first, second]
    with pytest.raises(ValueError, match="at least two"):
        found(store, first, first[:8])
    for too_short_or_wildcard in (first[:3], "%%%%", "____"):
        assert store.find_evaluations(too_short_or_wildcard) == []


def test_ambiguous_short_id_names_the_candidates(
    store: ProvenanceStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved(store), saved(store)
    both = store.list_evaluations()
    monkeypatch.setattr(store, "find_evaluations", lambda _: both)

    with pytest.raises(ValueError, match="matches several") as caught:
        found(store, "abcd", "efgh")

    assert all(e.evaluation_id in str(caught.value) for e in both)


@pytest.mark.parametrize("missing", ["not-a-uuid", str(uuid.uuid4())])
def test_unknown_evaluation_id(store: ProvenanceStore, missing: str) -> None:
    with pytest.raises(ValueError, match="No evaluation with id"):
        found(store, saved(store), missing)


def test_comparable_evaluations_have_no_warnings(store: ProvenanceStore) -> None:
    assert comparison_warnings(found(store, saved(store), saved(store))) == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"checksum": "other"}, "Different question files"),
        ({"corpus": "other"}, "Different corpora"),
        ({"top_k": 10}, "Different top-k"),
    ],
)
def test_differences_are_warned_about(
    store: ProvenanceStore, change: dict[str, Any], message: str
) -> None:
    pair = found(store, saved(store), saved(store, **change))

    (warning,) = comparison_warnings(pair)

    assert warning.startswith(message)


def test_cli_lists_and_compares(
    store: ProvenanceStore, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["evaluations"]) == 0
    assert "No evaluations yet" in capsys.readouterr().out

    old = {
        "overall": {k: METRICS[k] for k in ("questions", "recall", "precision")}
        | {"hit_rate": 1.0, "mrr": 1.0},
        "groups": {"B": METRICS},
    }
    first = saved(store, name="alpha")
    second = saved(store, name="beta", top_k=10, summary=old)

    assert main(["evaluations"]) == 0
    listing = capsys.readouterr().out
    for text in ("alpha", "beta", "questions.jsonl", "0.20", "0.60", "480"):
        assert text in listing
    lines = listing.splitlines()
    for evaluation in store.list_evaluations():
        (top,) = [i for i, line in enumerate(lines) if evaluation.evaluation_id in line]
        # Identity and scores on the first line, the full run ID on the second.
        assert "questions.jsonl" in lines[top] and "0.50" in lines[top]
        assert evaluation.run_id in lines[top + 1]
        assert evaluation.setup_id in lines[top + 1]

    assert main(["evaluations", "--run-name", "beta"]) == 0
    filtered = capsys.readouterr().out
    assert second in filtered and first not in filtered

    assert main(["compare", "--eval-ids", first[:8], second]) == 0
    compared = capsys.readouterr().out
    rows = [line.split() for line in compared.splitlines()]
    # Groups present in only one evaluation show "-" for the other.
    assert any(row[:3] == ["2", "-", "-"] for row in rows)
    assert any(row[:2] == ["all", "1"] for row in rows)
    assert "Different top-k" in compared


@pytest.mark.parametrize(
    "arguments",
    [["--run-name", "missing"], ["--run-id", "nope"]],
)
def test_cli_reports_unknown_run(
    store: ProvenanceStore,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
) -> None:
    assert main(["evaluations", *arguments]) == 1
    assert "No run" in capsys.readouterr().out


def test_cli_compare_reports_a_single_id(
    store: ProvenanceStore, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["compare", "--eval-ids", saved(store)]) == 1
    assert "at least two" in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments", [[], ["--eval-ids"], ["--eval-id", "a", "--eval-id", "b"]]
)
def test_compare_requires_eval_ids(arguments: list[str]) -> None:
    with pytest.raises(SystemExit, match="2"):
        main(["compare", *arguments])
