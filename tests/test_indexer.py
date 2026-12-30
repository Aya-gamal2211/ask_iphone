"""Tests for the ingestion steps, using fake Pinecone and vector-store objects."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pinecone.exceptions import NotFoundException

from ask_iphone.ingestion import indexer
from ask_iphone.ingestion.chunker import Chunk, ChunkerConfig
from ask_iphone.ingestion.indexer import (
    IndexMismatchError,
    IndexSpec,
    IngestionError,
    clear_namespace,
    ensure_index,
    run_ingestion,
    upload_chunks,
    wait_for_count,
)

SPEC = IndexSpec(
    name="test-index",
    namespace="ns",
    dimension=1536,
    metric="dotproduct",
    cloud="aws",
    region="us-east-1",
    ready_timeout_seconds=10,
)


# --- Fakes --------------------------------------------------------------------


class FakeIndex:
    """Records calls; ``counts`` are returned by successive stats calls."""

    def __init__(self, counts: list[int | None] | None = None, missing: bool = False) -> None:
        self.calls: list[str] = []
        self.counts = counts or []
        self.missing = missing

    def delete(self, *, delete_all: bool, namespace: str) -> None:
        self.calls.append(f"delete:{namespace}:{delete_all}")
        if self.missing:
            raise NotFoundException(status=404, reason="Namespace not found")

    def describe_index_stats(self) -> Any:
        count = self.counts.pop(0) if len(self.counts) > 1 else self.counts[0]
        namespaces = {} if count is None else {SPEC.namespace: SimpleNamespace(vector_count=count)}
        return SimpleNamespace(namespaces=namespaces)


class FakeClient:
    def __init__(
        self, existing: tuple[int, str] | None = None, index: FakeIndex | None = None
    ) -> None:
        self.existing = existing  # (dimension, metric) of an existing index
        self.created: dict[str, Any] | None = None
        self.index = index or FakeIndex(counts=[0])

    def has_index(self, name: str) -> bool:
        return self.existing is not None

    def describe_index(self, name: str) -> Any:
        assert self.existing is not None
        dimension, metric = self.existing
        return SimpleNamespace(dimension=dimension, metric=SimpleNamespace(value=metric))

    def create_index(self, **kwargs: Any) -> None:
        self.created = kwargs

    def Index(self, name: str) -> FakeIndex:  # noqa: N802
        return self.index


class FakeStore:
    def __init__(self, index: FakeIndex | None = None) -> None:
        self.batches: list[dict[str, Any]] = []
        self.index = index

    def add_documents(self, documents: list[Any], **kwargs: Any) -> list[str]:
        """Record what LangChain would upsert: IDs, texts and metadata."""
        if self.index is not None:
            self.index.calls.append("upload")
        self.batches.append(
            {
                "ids": [doc.id for doc in documents],
                "texts": [doc.page_content for doc in documents],
                "metadatas": [doc.metadata for doc in documents],
                **kwargs,
            }
        )
        return [doc.id for doc in documents]


def make_chunk(number: int) -> Chunk:
    return Chunk(
        chunk_id=f"id{number:03d}",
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


# --- ensure_index -------------------------------------------------------------


def test_missing_index_is_created_with_dot_product() -> None:
    client = FakeClient(existing=None)
    assert ensure_index(client, SPEC) is True
    assert client.created is not None
    assert client.created["metric"] == "dotproduct"
    assert client.created["dimension"] == 1536
    assert client.created["name"] == "test-index"


def test_matching_index_is_reused() -> None:
    client = FakeClient(existing=(1536, "dotproduct"))
    assert ensure_index(client, SPEC) is False
    assert client.created is None


@pytest.mark.parametrize("existing", [(3072, "dotproduct"), (1536, "cosine")])
def test_mismatched_index_is_refused(existing: tuple[int, str]) -> None:
    with pytest.raises(IndexMismatchError, match="test-index"):
        ensure_index(FakeClient(existing=existing), SPEC)


# --- clear_namespace and wait_for_count ---------------------------------------


def test_clear_deletes_all_records_in_the_namespace() -> None:
    index = FakeIndex()
    clear_namespace(index, "ns")
    assert index.calls == ["delete:ns:True"]


def test_clearing_a_namespace_that_does_not_exist_is_not_an_error() -> None:
    clear_namespace(FakeIndex(missing=True), "ns")


def test_wait_returns_once_the_count_arrives() -> None:
    index = FakeIndex(counts=[None, 5, 278])
    pauses: list[float] = []
    assert wait_for_count(index, "ns", 278, 60, sleep=pauses.append) == 278
    assert len(pauses) == 2


def test_wait_times_out_with_a_clear_error() -> None:
    index = FakeIndex(counts=[100])
    ticks = iter(range(0, 1000, 5))
    with pytest.raises(IngestionError, match="holds 100 records"):
        wait_for_count(index, "ns", 278, 30, sleep=lambda _: None, clock=lambda: next(ticks))


# --- upload_chunks ------------------------------------------------------------


def test_upload_uses_chunk_ids_metadata_and_batches() -> None:
    chunks = [make_chunk(n) for n in range(1, 279)]
    store = FakeStore()
    assert upload_chunks(store, chunks, 100, {"embedding_model": "m"}) == 278
    assert [len(batch["ids"]) for batch in store.batches] == [100, 100, 78]
    first = store.batches[0]
    assert first["ids"][0] == "id001"
    assert first["texts"][0] == chunks[0].text
    metadata = first["metadatas"][0]
    assert metadata["section_path"] == "Basics > Topic 1"
    assert metadata["page_start"] == 1
    assert metadata["embedding_model"] == "m"
    assert all(
        value is not None
        for batch in store.batches
        for m in batch["metadatas"]
        for value in m.values()
    )


# --- run_ingestion ------------------------------------------------------------


@pytest.fixture
def fake_pdf(monkeypatch: pytest.MonkeyPatch) -> Path:
    """Skip real parsing: prepare_chunks returns three chunks."""
    chunks = [make_chunk(n) for n in (1, 2, 3)]
    monkeypatch.setattr(indexer, "prepare_chunks", lambda path, config: ("guide.pdf", 3, chunks))
    return Path("guide.pdf")


def _settings() -> Any:
    return SimpleNamespace(
        pinecone_index_name=SPEC.name,
        pinecone_namespace=SPEC.namespace,
        embedding_dim=SPEC.dimension,
        pinecone_metric=SPEC.metric,
        pinecone_cloud=SPEC.cloud,
        pinecone_region=SPEC.region,
        index_ready_timeout_seconds=SPEC.ready_timeout_seconds,
        embedding_batch_size=100,
        embedding_model="text-embedding-3-small",
    )


def test_full_run_clears_before_uploading(fake_pdf: Path) -> None:
    index = FakeIndex(counts=[0, 3])
    client = FakeClient(existing=(1536, "dotproduct"), index=index)
    store = FakeStore(index)
    report = run_ingestion(
        fake_pdf, ChunkerConfig(), settings=_settings(), client=client, store=store
    )
    assert index.calls == ["delete:ns:True", "upload"]
    assert report.vector_count == 3
    assert report.index_created is False
    assert "Records:      3 in the namespace" in report.lines()


def test_mismatch_stops_before_anything_is_deleted(fake_pdf: Path) -> None:
    index = FakeIndex(counts=[0])
    client = FakeClient(existing=(1536, "cosine"), index=index)
    with pytest.raises(IndexMismatchError):
        run_ingestion(
            fake_pdf,
            ChunkerConfig(),
            settings=_settings(),
            client=client,
            store=FakeStore(index),
        )
    assert index.calls == []


def test_dry_run_makes_no_calls(fake_pdf: Path) -> None:
    index = FakeIndex(counts=[0])
    client = FakeClient(existing=(1536, "dotproduct"), index=index)
    store = FakeStore(index)
    report = run_ingestion(fake_pdf, ChunkerConfig(), client=client, store=store, dry_run=True)
    assert index.calls == []
    assert store.batches == []
    assert len(report.chunks) == 3
    assert "Dry run:      nothing was embedded or uploaded" in report.lines()


def test_full_run_needs_settings(fake_pdf: Path) -> None:
    with pytest.raises(IngestionError, match="settings"):
        run_ingestion(fake_pdf, ChunkerConfig())
