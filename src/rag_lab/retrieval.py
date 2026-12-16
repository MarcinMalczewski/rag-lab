"""Run-scoped dense retrieval: Qdrant finds chunks, PostgreSQL supplies text."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from rag_lab.chunker import token_spans
from rag_lab.embeddings import Embedder
from rag_lab.provenance import ProvenanceStore, Run
from rag_lab.vector_store import QdrantIndex


@dataclass(frozen=True)
class Passage:
    """A retrieved chunk with canonical text and metadata from PostgreSQL."""

    rank: int
    score: float
    chunk_id: str
    document_id: str
    title: str | None
    text: str
    start_char: int
    end_char: int
    metadata: dict[str, Any]


@dataclass(frozen=True)
class SearchResult:
    """Passages plus what was searched, for display and evaluation."""

    run_id: str
    corpus_version: str
    collection: str
    passages: list[Passage]


def search_run(
    query: str,
    run: Run,
    embedder: Embedder,
    index: QdrantIndex,
    store: ProvenanceStore,
    top_k: int = 5,
) -> SearchResult:
    """Embed the query and return the best passages of one complete run, with
    text and metadata read from PostgreSQL.

    The embedder must belong to the run's setup.
    """
    collection, corpus_version = _searchable(run)
    vector = embedder.embed_query(query)
    passages = _passages(vector, run.run_id, collection, corpus_version, index, store)
    return SearchResult(run.run_id, corpus_version, collection, passages(top_k))


def search_run_within(
    query: str,
    run: Run,
    embedder: Embedder,
    index: QdrantIndex,
    store: ProvenanceStore,
    token_budget: int,
) -> SearchResult:
    """Like `search_run`, but return as much ranked text as fits the budget."""
    collection, corpus_version = _searchable(run)
    vector = embedder.embed_query(query)
    passages = _passages(vector, run.run_id, collection, corpus_version, index, store)
    limit = 20
    while True:
        found = passages(limit)
        total = sum(len(token_spans(p.text)) for p in found)
        # Enough text, or the run has nothing more to give.
        if total >= token_budget or len(found) < limit:
            break
        limit *= 2
    return SearchResult(
        run.run_id, corpus_version, collection, fit_to_budget(found, token_budget)
    )


def fit_to_budget(passages: list[Passage], token_budget: int) -> list[Passage]:
    """Keep passages in rank order up to the budget, cutting the first that
    does not fit down to its beginning.

    Text repeated by overlapping passages uses the budget every time.
    """
    kept: list[Passage] = []
    remaining = token_budget
    for passage in passages:
        if remaining <= 0:
            break
        spans = token_spans(passage.text)
        if len(spans) > remaining:
            text = passage.text[: spans[remaining - 1][1]]
            end = passage.start_char + len(text)
            kept.append(replace(passage, text=text, end_char=end))
            break
        kept.append(passage)
        remaining -= len(spans)
    return kept


def _searchable(run: Run) -> tuple[str, str]:
    if run.collection is None or run.corpus_version is None:
        raise ValueError(f"Run {run.run_id} has nothing to search.")
    return run.collection, run.corpus_version


def _passages(
    vector: list[float],
    run_id: str,
    collection: str,
    corpus_version: str,
    index: QdrantIndex,
    store: ProvenanceStore,
) -> Callable[[int], list[Passage]]:
    """Return a function that fetches the best `limit` passages for a vector."""

    def fetch(limit: int) -> list[Passage]:
        hits = index.search(collection, vector, limit, run_id=run_id)
        documents = store.get_documents(
            corpus_version, sorted({str(h.payload["document_id"]) for h in hits})
        )
        passages = []
        for rank, hit in enumerate(hits, start=1):
            document = documents[str(hit.payload["document_id"])]
            start, end = int(hit.payload["start_char"]), int(hit.payload["end_char"])
            passages.append(
                Passage(
                    rank=rank,
                    score=hit.score,
                    chunk_id=str(hit.payload["chunk_id"]),
                    document_id=document.document_id,
                    title=document.title,
                    text=document.text[start:end],
                    start_char=start,
                    end_char=end,
                    metadata=document.metadata,
                )
            )
        return passages

    return fetch
