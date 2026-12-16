from collections.abc import Iterator

import pytest

from conftest import FakeEmbedder, unique_id
from rag_lab.chunker import chunk_document, token_spans
from rag_lab.cli import build_parser, main
from rag_lab.comparison import comparison_warnings
from rag_lab.documents import Document
from rag_lab.evaluation import Span, answer_coverage
from rag_lab.indexing import index_chunks
from rag_lab.provenance import ProvenanceStore, Run
from rag_lab.retrieval import Passage, fit_to_budget, search_run_within
from rag_lab.settings import get_settings
from rag_lab.setups import get_setup
from rag_lab.vector_store import QdrantIndex


def passage(rank: int, text: str, start: int = 0, doc: str = "d") -> Passage:
    end = start + len(text)
    return Passage(rank, 0.5, f"c{rank}", doc, None, text, start, end, {})


def tokens(passages: list[Passage]) -> list[int]:
    return [len(token_spans(p.text)) for p in passages]


def test_budget_keeps_rank_order_and_cuts_the_first_that_does_not_fit() -> None:
    ranked = [passage(1, "a b c"), passage(2, "d, e f g", start=10), passage(3, "h")]

    kept = fit_to_budget(ranked, 5)

    assert [p.rank for p in kept] == [1, 2]  # rank 3 would fit but comes later
    assert tokens(kept) == [3, 2]
    assert kept[1].text == "d,"
    assert (kept[1].start_char, kept[1].end_char) == (10, 12)


@pytest.mark.parametrize(
    ("budget", "expected"), [(1, [1]), (3, [3]), (4, [3, 1]), (99, [3, 3])]
)
def test_budget_sizes(budget: int, expected: list[int]) -> None:
    ranked = [passage(1, "a b c"), passage(2, "d e f")]

    assert tokens(fit_to_budget(ranked, budget)) == expected


def test_coverage_is_the_share_of_answer_characters_counted_once() -> None:
    spans = (Span("d", 0, 10), Span("e", 0, 10))
    overlapping = [passage(1, "x" * 5), passage(2, "x" * 5)]

    assert answer_coverage(spans, overlapping) == 0.25
    assert answer_coverage(spans, [passage(1, "x" * 10, doc="e")]) == 0.5
    assert answer_coverage(spans, []) == 0.0
    # Overlapping answer spans are not counted twice either.
    twice = (Span("d", 0, 10), Span("d", 0, 10))
    assert answer_coverage(twice, overlapping) == 0.5


DOCUMENT = Document("a", " ".join(f"w{i}" for i in range(3000)))


@pytest.fixture
def store(
    postgres_settings: None, monkeypatch: pytest.MonkeyPatch
) -> Iterator[ProvenanceStore]:
    # An own schema: these runs use a real setup, and must not be seen by tests
    # that search that setup's newest run.
    monkeypatch.setenv("PROVENANCE_SCHEMA", unique_id("budget").replace("-", "_"))
    settings = get_settings()
    with ProvenanceStore(settings.postgres_dsn, settings.provenance_schema) as store:
        yield store


def indexed(store: ProvenanceStore, index: QdrantIndex) -> Run:
    setup = get_setup("nomic-prefixed-naive-100-0")
    store.register_setup(setup)
    corpus = unique_id("corpus")
    run_id = store.start_run(setup.id, "t", corpus)
    store.save_documents(corpus, [DOCUMENT])
    result = index_chunks(
        chunk_document(DOCUMENT, setup),
        setup,
        run_id,
        corpus,
        FakeEmbedder(768),
        index,
    )
    store.add_vector_refs(run_id, result.collection, result.point_ids)
    store.finish_run(run_id)
    run = store.get_run(run_id)
    assert run is not None
    return run


@pytest.mark.parametrize(("budget", "total"), [(50, 50), (2550, 2550), (9999, 3000)])
def test_search_fetches_enough_results_to_fill_the_budget(
    store: ProvenanceStore, qdrant_url: str, budget: int, total: int
) -> None:
    index = QdrantIndex(qdrant_url)
    run = indexed(store, index)

    result = search_run_within("q", run, FakeEmbedder(768), index, store, budget)

    # 2550 needs more than the first batch of 20 chunks; 9999 exceeds the run.
    assert sum(tokens(result.passages)) == total
    for p in result.passages:
        assert DOCUMENT.text[p.start_char : p.end_char] == p.text


def test_cli_saves_the_budget_and_compare_warns(
    store: ProvenanceStore,
    qdrant_url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr("rag_lab.cli.get_embedder", lambda *_: FakeEmbedder(768))
    run = indexed(store, QdrantIndex(qdrant_url))
    questions = tmp_path_factory.mktemp("q") / "questions.jsonl"
    questions.write_text(
        '{"id": "x", "group": "A", "question": "q", "relevant": '
        '[{"document_id": "a", "start_char": 0, "end_char": 9}]}\n',
        encoding="utf-8",
    )
    evaluate = ["evaluate", "--run-id", run.run_id, "--questions", str(questions)]

    assert main([*evaluate, "--token-budget", "150"]) == 0
    assert "limit 150 tok" in capsys.readouterr().out
    assert main(evaluate) == 0

    budgeted, plain = store.list_evaluations(run.run_id)
    assert (budgeted.top_k, budgeted.token_budget) == (None, 150)
    assert (plain.top_k, plain.token_budget) == (5, None)
    assert budgeted.summary["overall"]["retrieved_tokens"] == 150
    assert "coverage" in budgeted.summary["overall"]
    (warning,) = comparison_warnings([budgeted, plain])
    assert warning.startswith("Different limits")
    assert comparison_warnings([budgeted, budgeted]) == []


@pytest.mark.parametrize(
    "limits",
    [
        ["--top-k", "5", "--token-budget", "100"],
        ["--token-budget", "0"],
        ["--top-k", "-1"],
    ],
)
def test_invalid_limits_are_rejected(limits: list[str]) -> None:
    arguments = ["evaluate", "--setup", "s", "--questions", "q", *limits]

    with pytest.raises(SystemExit, match="2"):
        build_parser().parse_args(arguments)
