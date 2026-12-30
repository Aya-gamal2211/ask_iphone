"""Tests for the shared embeddings and vector-store setup, on an in-memory Qdrant."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from ask_iphone.vectorstore import (
    CollectionMismatchError,
    check_collection,
    make_embeddings,
    make_qdrant,
    open_vector_store,
)

COLLECTION = "test-collection"


def _settings() -> Any:
    return SimpleNamespace(
        embedding_model="text-embedding-3-small",
        embedding_dim=4,
        embedding_batch_size=100,
        openai_api_key=SecretStr("sk-test"),
        qdrant_url="https://example.cloud.qdrant.io:6333",
        qdrant_api_key=SecretStr("qd-test"),
        qdrant_collection=COLLECTION,
        qdrant_timeout_seconds=10,
        llm_timeout_seconds=20.0,
        llm_max_retries=2,
    )


def _client(size: int = 4, distance: Distance = Distance.COSINE) -> QdrantClient:
    client = QdrantClient(":memory:")
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=size, distance=distance))
    return client


def test_embeddings_use_the_configured_model_and_size() -> None:
    embeddings = make_embeddings(_settings())
    assert embeddings.model == "text-embedding-3-small"
    assert embeddings.dimensions == 4
    assert embeddings.chunk_size == 100
    assert embeddings.max_retries == 2


def test_qdrant_client_is_created_without_connecting() -> None:
    assert isinstance(make_qdrant(_settings()), QdrantClient)


def test_vector_store_opens_a_matching_collection() -> None:
    store = open_vector_store(_settings(), client=_client())
    assert store.collection_name == COLLECTION
    assert store.distance == Distance.COSINE


@pytest.mark.parametrize(
    ("size", "distance"), [(8, Distance.COSINE), (4, Distance.DOT), (4, Distance.EUCLID)]
)
def test_mismatched_collection_is_refused(size: int, distance: Distance) -> None:
    with pytest.raises(CollectionMismatchError, match=COLLECTION):
        check_collection(_client(size, distance), COLLECTION, 4)


def test_batch_search_returns_one_ranked_list_per_vector() -> None:
    from langchain_core.documents import Document

    from ask_iphone.vectorstore import GuideVectorStore

    client = _client()
    store = GuideVectorStore(
        client,
        COLLECTION,
        embedding=None,
        validate_embeddings=False,
        validate_collection_config=False,
    )
    points = [
        PointStruct(id=n, vector=v, payload={"page_content": c, "metadata": {"chunk_id": c}})
        for n, v, c in [(1, [1, 0, 0, 0], "a"), (2, [0, 1, 0, 0], "b")]
    ]
    client.upsert(COLLECTION, points=points)
    results = store.similarity_search_with_score_by_vectors([[1, 0, 0, 0], [0, 1, 0.1, 0]], k=2)
    assert [[d.metadata["chunk_id"] for d, _ in r] for r in results] == [["a", "b"], ["b", "a"]]
    assert isinstance(results[0][0][0], Document)
    assert results[0][0][1] > results[0][1][1]
    assert store.similarity_search_with_score_by_vectors([], k=2) == []
