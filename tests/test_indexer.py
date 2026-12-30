"""Tests for the ingestion steps, on an in-memory Qdrant with fake embeddings."""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from ask_iphone.ingestion import indexer
from ask_iphone.ingestion.chunker import Chunk, ChunkerConfig
from ask_iphone.ingestion.indexer import (
    IngestionError,
    recreate_collection,
    run_ingestion,
    upload_chunks,
    verify_count,
)

COLLECTION = "test-collection"
DIM = 8


def make_chunk(number: int) -> Chunk:
    return Chunk(
        chunk_id=str(uuid.uuid5(uuid.NAMESPACE_DNS, str(number))),
        source="guide.pdf",
        text=f"Basics > Topic {number}\n\nBody {number}.",
        body=f"Body {number}.",
        chapter="Basics",
        section=f"Topic {number}",
        subsection="",
        section_path=f"Basics > Topic {number}",
        page_start=number,
        page_end=number,
        page_label_start=str(number),
        page_label_end=str(number),
        chunk_index=0,
        chunks_in_section=1,
        token_count=10,
    )


def _store(client: QdrantClient) -> QdrantVectorStore:
    return QdrantVectorStore(
        client=client, collection_name=COLLECTION, embedding=DeterministicFakeEmbedding(size=DIM)
    )


def _settings() -> Any:
    return SimpleNamespace(
        qdrant_collection=COLLECTION,
        embedding_dim=DIM,
        embedding_batch_size=2,
        embedding_model="text-embedding-3-small",
    )


# --- recreate_collection ------------------------------------------------------


def test_missing_collection_is_created_with_cosine() -> None:
    client = QdrantClient(":memory:")
    assert recreate_collection(client, COLLECTION, DIM) is False
    vectors = client.get_collection(COLLECTION).config.params.vectors
    assert (vectors.size, vectors.distance) == (DIM, Distance.COSINE)


def test_existing_collection_is_replaced_empty_with_the_new_settings() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=3, distance=Distance.DOT))
    old = QdrantVectorStore(
        client, COLLECTION, DeterministicFakeEmbedding(size=3), distance=Distance.DOT
    )
    upload_chunks(old, [make_chunk(1)], 10)  # an older run, with another model and distance
    assert recreate_collection(client, COLLECTION, DIM) is True
    assert client.count(COLLECTION, exact=True).count == 0
    assert client.get_collection(COLLECTION).config.params.vectors.size == DIM


# --- upload_chunks and verify_count -------------------------------------------


def test_upload_stores_ids_text_and_citation_metadata() -> None:
    client = QdrantClient(":memory:")
    recreate_collection(client, COLLECTION, DIM)
    chunks = [make_chunk(n) for n in range(1, 6)]
    assert upload_chunks(_store(client), chunks, 2, {"embedding_model": "m"}) == 5
    assert verify_count(client, COLLECTION, 5) == 5

    point = client.retrieve(COLLECTION, [chunks[0].chunk_id])[0]
    assert point.payload["page_content"] == chunks[0].text
    metadata = point.payload["metadata"]
    assert metadata["chunk_id"] == chunks[0].chunk_id
    assert metadata["section_path"] == "Basics > Topic 1"
    assert metadata["page_start"] == 1
    assert metadata["embedding_model"] == "m"
    assert all(value is not None for value in metadata.values())


def test_uploading_twice_overwrites_instead_of_duplicating() -> None:
    client = QdrantClient(":memory:")
    recreate_collection(client, COLLECTION, DIM)
    chunks = [make_chunk(n) for n in range(1, 4)]
    upload_chunks(_store(client), chunks, 10)
    upload_chunks(_store(client), chunks, 10)
    assert verify_count(client, COLLECTION, 3) == 3


def test_wrong_count_is_an_error() -> None:
    client = QdrantClient(":memory:")
    recreate_collection(client, COLLECTION, DIM)
    with pytest.raises(IngestionError, match="holds 0 points; expected 3"):
        verify_count(client, COLLECTION, 3)


# --- run_ingestion ------------------------------------------------------------


@pytest.fixture
def fake_pdf(monkeypatch: pytest.MonkeyPatch) -> Path:
    """Skip real parsing: prepare_chunks returns three chunks."""
    chunks = [make_chunk(n) for n in (1, 2, 3)]
    monkeypatch.setattr(indexer, "prepare_chunks", lambda path, config: ("guide.pdf", 3, chunks))
    return Path("guide.pdf")


def test_full_run_replaces_old_points_with_the_new_chunks(fake_pdf: Path) -> None:
    client = QdrantClient(":memory:")
    recreate_collection(client, COLLECTION, DIM)
    upload_chunks(_store(client), [make_chunk(n) for n in range(10, 15)], 10)  # an older run

    report = run_ingestion(
        fake_pdf, ChunkerConfig(), settings=_settings(), client=client, store=_store(client)
    )
    assert report.point_count == 3
    assert report.replaced_existing is True
    assert "Points:       3 in the collection" in report.lines()


def test_dry_run_makes_no_calls(fake_pdf: Path) -> None:
    client = QdrantClient(":memory:")
    report = run_ingestion(fake_pdf, ChunkerConfig(), client=client, dry_run=True)
    assert not client.collection_exists(COLLECTION)
    assert len(report.chunks) == 3
    assert "Dry run:      nothing was embedded or uploaded" in report.lines()


def test_full_run_needs_settings(fake_pdf: Path) -> None:
    with pytest.raises(IngestionError, match="settings"):
        run_ingestion(fake_pdf, ChunkerConfig())
