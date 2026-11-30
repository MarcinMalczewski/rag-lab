"""Qdrant access: one collection per run, one point per chunk."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models


@dataclass(frozen=True)
class SearchHit:
    """One search result: point ID, similarity score and payload."""

    point_id: str
    score: float
    payload: dict[str, Any]


PAYLOAD_INDEXES = ("setup_id", "run_id", "document_id")
UPSERT_BATCH_SIZE = 128


def run_collection(run_id: str) -> str:
    """Name of the collection that belongs to one run."""
    return f"run-{run_id}"


def _matching(payload_equals: dict[str, str]) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in payload_equals.items()
        ]
    )


class QdrantIndex:
    """Thin wrapper over the Qdrant client for the operations the lab needs."""

    def __init__(self, url: str, api_key: str | None = None) -> None:
        self._client = QdrantClient(url=url, api_key=api_key or None)

    def close(self) -> None:
        self._client.close()

    def ensure_collection(self, name: str, dimensions: int) -> bool:
        """Create the cosine collection if missing; return True when created."""
        if self._client.collection_exists(name):
            vectors: Any = self._client.get_collection(name).config.params.vectors
            if vectors.size != dimensions:
                raise ValueError(
                    f"Collection '{name}' has {vectors.size} dimensions, "
                    f"expected {dimensions}."
                )
            return False
        self._client.create_collection(
            name,
            vectors_config=models.VectorParams(
                size=dimensions, distance=models.Distance.COSINE
            ),
        )
        for field in PAYLOAD_INDEXES:
            self._client.create_payload_index(
                name, field, field_schema=models.PayloadSchemaType.KEYWORD
            )
        return True

    def upsert(
        self,
        name: str,
        ids: Sequence[str],
        vectors: Sequence[Sequence[float]],
        payloads: Sequence[dict[str, Any]],
    ) -> None:
        """Insert or overwrite points; existing IDs are replaced."""
        for start in range(0, len(ids), UPSERT_BATCH_SIZE):
            end = start + UPSERT_BATCH_SIZE
            self._client.upsert(
                name,
                points=[
                    models.PointStruct(id=i, vector=list(v), payload=p)
                    for i, v, p in zip(
                        ids[start:end],
                        vectors[start:end],
                        payloads[start:end],
                        strict=True,
                    )
                ],
                wait=True,
            )

    def payload(self, name: str, point_id: str) -> dict[str, Any]:
        """Return the payload of one point."""
        (point,) = self._client.retrieve(name, ids=[point_id], with_payload=True)
        return dict(point.payload or {})

    def search(
        self,
        name: str,
        vector: Sequence[float],
        top_k: int,
        **payload_equals: str,
    ) -> list[SearchHit]:
        """Dense search restricted to points whose payload fields match."""
        if not self._client.collection_exists(name):
            raise ValueError(f"Collection '{name}' does not exist; ingest first.")
        response = self._client.query_points(
            name,
            query=list(vector),
            query_filter=_matching(payload_equals),
            limit=top_k,
            with_payload=True,
        )
        return [
            SearchHit(str(point.id), point.score, dict(point.payload or {}))
            for point in response.points
        ]

    def count(self, name: str, **payload_equals: str) -> int:
        """Exact number of points whose payload fields equal the given values."""
        return self._client.count(
            name, count_filter=_matching(payload_equals), exact=True
        ).count

    def delete_points(self, name: str, **payload_equals: str) -> None:
        """Delete the points whose payload fields equal the given values."""
        if not payload_equals:
            raise ValueError("Refusing to delete points without a filter.")
        if self._client.collection_exists(name):
            self._client.delete(
                name,
                points_selector=models.FilterSelector(filter=_matching(payload_equals)),
                wait=True,
            )

    def delete_collection(self, name: str) -> None:
        """Drop a collection if it exists."""
        if self._client.collection_exists(name):
            self._client.delete_collection(name)

    def exists(self, name: str) -> bool:
        return self._client.collection_exists(name)
