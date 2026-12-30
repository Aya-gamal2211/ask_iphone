"""Embed the guide's chunks and upload them to Pinecone.

Run once, offline, by ``scripts/ingest.py``; the chatbot only reads the index.
Every step receives the client, index or store it uses, so tests can pass in
fakes and no test touches the network.

Order of a full run:

1. Parse the PDF and chunk it.
2. Make sure the index exists with the expected vector size and metric
   (create it if missing; refuse to continue on a mismatch).
3. Clear the namespace and wait until it is empty, so no chunk from an earlier
   run survives and a late delete cannot remove the new records.
4. Embed and upload the chunks in batches, with the chunk IDs as record IDs.
5. Wait until the index reports every record.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from ask_iphone.ingestion.chunker import Chunk, ChunkerConfig, chunk_document
from ask_iphone.ingestion.pdf_parser import parse_pdf

if TYPE_CHECKING:
    from langchain_core.documents import Document

    from ask_iphone.config import Settings

logger = logging.getLogger(__name__)

POLL_SECONDS = 2.0


class IngestionError(RuntimeError):
    """Raised when ingestion cannot complete safely."""


class IndexMismatchError(IngestionError):
    """Raised when an existing index does not match the settings."""


# --- Interfaces of the Pinecone and LangChain objects this module uses -------


class IndexLike(Protocol):
    """The parts of ``pinecone.Index`` used here."""

    def delete(self, *, delete_all: bool, namespace: str) -> Any:
        """Delete records; with ``delete_all=True``, every record in the namespace."""
        ...

    def describe_index_stats(self) -> Any:
        """Return index statistics, including the record count per namespace."""
        ...


class ClientLike(Protocol):
    """The parts of ``pinecone.Pinecone`` used here."""

    def has_index(self, name: str) -> bool:
        """Return True if an index with this name exists in the project."""
        ...

    def describe_index(self, name: str) -> Any:
        """Return the index's configuration: dimension, metric, status."""
        ...

    def create_index(self, **kwargs: Any) -> Any:
        """Create an index and, with a timeout, wait until it is ready."""
        ...

    def Index(self, name: str) -> IndexLike:  # noqa: N802  (Pinecone's own method name)
        """Open a connection to the named index for reading and writing records."""
        ...


class StoreLike(Protocol):
    """The part of ``PineconeVectorStore`` used here."""

    def add_documents(self, documents: list[Document], **kwargs: Any) -> list[str]:
        """Embed the documents and upsert them, using each document's ID."""
        ...


# --- Settings and report ------------------------------------------------------


@dataclass(frozen=True)
class IndexSpec:
    """What the index must look like."""

    name: str
    namespace: str
    dimension: int
    metric: str
    cloud: str
    region: str
    ready_timeout_seconds: int

    @classmethod
    def from_settings(cls, settings: Settings) -> IndexSpec:
        """Read the index requirements from the application settings."""
        return cls(
            name=settings.pinecone_index_name,
            namespace=settings.pinecone_namespace,
            dimension=settings.embedding_dim,
            metric=settings.pinecone_metric,
            cloud=settings.pinecone_cloud,
            region=settings.pinecone_region,
            ready_timeout_seconds=settings.index_ready_timeout_seconds,
        )


@dataclass
class IngestReport:
    """What a run did, printed by the ingestion script."""

    source: str
    page_count: int
    chunks: list[Chunk]
    dry_run: bool
    index_created: bool = False
    vector_count: int | None = None
    stage_seconds: dict[str, float] = field(default_factory=dict)

    def lines(self) -> list[str]:
        """Return the report as printable lines.

        Covers the source, the chunk count (with how many sections were split
        and how many chunks cross a page break), token statistics, whether the
        index was created, the final record count, and the time per stage.
        """
        tokens = sorted(chunk.token_count for chunk in self.chunks)
        split = {c.section_path for c in self.chunks if c.chunks_in_section > 1}
        cross_page = sum(1 for c in self.chunks if c.page_end > c.page_start)
        p90 = tokens[int(0.9 * (len(tokens) - 1))]
        lines = [
            f"Source:       {self.source} ({self.page_count} pages)",
            f"Chunks:       {len(self.chunks)}"
            f" ({len(split)} sections split, {cross_page} cross a page break)",
            f"Tokens:       min {tokens[0]}, median {int(statistics.median(tokens))},"
            f" 90th %ile {p90}, max {tokens[-1]}, total {sum(tokens):,}",
        ]
        if self.dry_run:
            lines.append("Dry run:      nothing was embedded or uploaded")
        else:
            lines.append(f"Index:        {'created' if self.index_created else 'already existed'}")
            lines.append(f"Records:      {self.vector_count} in the namespace")
        timings = ", ".join(f"{stage} {secs:.1f}s" for stage, secs in self.stage_seconds.items())
        lines.append(f"Time:         {timings}")
        return lines


# --- Steps --------------------------------------------------------------------


def prepare_chunks(pdf_path: Path, config: ChunkerConfig) -> tuple[str, int, list[Chunk]]:
    """Parse and chunk the PDF.

    Args:
        pdf_path: The user guide.
        config: Chunk size limits.

    Returns:
        The file name, its page count and the chunks in document order.

    Raises:
        IngestionError: if the PDF yields no chunks.
    """
    document = parse_pdf(pdf_path)
    chunks = chunk_document(document.blocks, document.source, config)
    if not chunks:
        raise IngestionError(f"{pdf_path.name} produced no chunks; nothing to upload")
    return document.source, document.page_count, chunks


def ensure_index(client: ClientLike, spec: IndexSpec) -> bool:
    """Create the index if it is missing, or check that the existing one matches.

    A mismatch is refused rather than worked around: vectors of the wrong size
    are rejected, and a different metric would change every score.

    Args:
        client: Pinecone client.
        spec: Required name, vector size, metric and location.

    Returns:
        True if the index was created by this call.

    Raises:
        IndexMismatchError: if an existing index has another size or metric.
    """
    if client.has_index(spec.name):
        description = client.describe_index(spec.name)
        metric = getattr(description.metric, "value", description.metric)
        if (description.dimension, metric) != (spec.dimension, spec.metric):
            raise IndexMismatchError(
                f"Index '{spec.name}' has dimension {description.dimension} and metric "
                f"'{metric}', but the settings need {spec.dimension} and '{spec.metric}'. "
                "Use another PINECONE_INDEX_NAME, or delete the index in the Pinecone "
                "console and run again."
            )
        logger.info("Index '%s' exists and matches the settings", spec.name)
        return False

    from pinecone import ServerlessSpec

    logger.info("Creating index '%s' (%s, %d dims)", spec.name, spec.metric, spec.dimension)
    client.create_index(
        name=spec.name,
        dimension=spec.dimension,
        metric=spec.metric,
        spec=ServerlessSpec(cloud=spec.cloud, region=spec.region),
        timeout=spec.ready_timeout_seconds,  # waits until the index is ready
    )
    return True


def clear_namespace(index: IndexLike, namespace: str) -> None:
    """Delete every record in the namespace.

    On the first run the namespace does not exist yet, which Pinecone reports
    as "not found"; that is the state we want, so it is not an error.
    """
    from pinecone.exceptions import NotFoundException

    try:
        index.delete(delete_all=True, namespace=namespace)
        logger.info("Cleared namespace '%s'", namespace)
    except NotFoundException:
        logger.info("Namespace '%s' does not exist yet; nothing to clear", namespace)


def namespace_count(index: IndexLike, namespace: str) -> int:
    """Return how many records the index reports in the namespace.

    A namespace that does not exist yet (first run, or just cleared) is
    missing from the statistics and counts as 0.
    """
    summary = index.describe_index_stats().namespaces.get(namespace)
    return int(summary.vector_count) if summary is not None else 0


def wait_for_count(
    index: IndexLike,
    namespace: str,
    expected: int,
    timeout_seconds: float,
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Wait until the namespace holds exactly ``expected`` records.

    Pinecone applies writes and deletes a few seconds after accepting them,
    so the count is polled rather than read once.

    Args:
        index: The Pinecone index.
        namespace: Namespace to watch.
        expected: Record count to wait for.
        timeout_seconds: How long to wait before giving up.
        sleep: Pause function; tests replace it to run instantly.
        clock: Time source; tests replace it to simulate waiting.

    Returns:
        The final count, equal to ``expected``.

    Raises:
        IngestionError: if the count does not reach ``expected`` in time.
    """
    deadline = clock() + timeout_seconds
    while True:
        count = namespace_count(index, namespace)
        if count == expected:
            return count
        if clock() >= deadline:
            raise IngestionError(
                f"Namespace '{namespace}' holds {count} records after "
                f"{timeout_seconds:.0f}s; expected {expected}"
            )
        sleep(POLL_SECONDS)


def upload_chunks(
    store: StoreLike,
    chunks: Sequence[Chunk],
    batch_size: int,
    extra_metadata: dict[str, str] | None = None,
) -> int:
    """Embed and upload the chunks in batches.

    Each chunk becomes a LangChain ``Document`` (``Chunk.to_document``): the
    record's ID is the chunk's stable ID, its vector is the embedding of
    ``chunk.text`` (breadcrumb + passage), and its metadata is the chunk's
    citation data plus ``extra_metadata``.

    Args:
        store: LangChain vector store; it embeds the documents and upserts them.
        chunks: Chunks to upload.
        batch_size: Chunks per embedding request and per upsert.
        extra_metadata: Fields added to every record, such as the embedding model.

    Returns:
        The number of records uploaded.
    """
    extra = extra_metadata or {}
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        store.add_documents(
            [chunk.to_document(**extra) for chunk in batch],
            batch_size=len(batch),
            embedding_chunk_size=len(batch),
            async_req=False,
        )
        logger.info("Uploaded %d / %d chunks", start + len(batch), len(chunks))
    return len(chunks)


def run_ingestion(
    pdf_path: Path,
    chunker_config: ChunkerConfig,
    *,
    settings: Settings | None = None,
    client: ClientLike | None = None,
    store: StoreLike | None = None,
    dry_run: bool = False,
) -> IngestReport:
    """Run the whole ingestion and report what it did.

    Args:
        pdf_path: The user guide.
        chunker_config: Chunk size limits.
        settings: Required unless ``dry_run``; supplies the index and models.
        client: Pinecone client; created from the settings if omitted.
        store: Vector store; opened from the settings if omitted.
        dry_run: Parse and chunk only, with no API calls and no keys needed.

    Returns:
        The run's report.

    Raises:
        IngestionError: if a step cannot complete; nothing is deleted when the
            index does not match the settings.
    """
    seconds: dict[str, float] = {}
    with _timed(seconds, "parse+chunk"):
        source, page_count, chunks = prepare_chunks(pdf_path, chunker_config)
    report = IngestReport(source, page_count, chunks, dry_run, stage_seconds=seconds)
    if dry_run:
        return report
    if settings is None:
        raise IngestionError("settings are required for a full run")

    from ask_iphone.vectorstore import make_pinecone, open_vector_store

    spec = IndexSpec.from_settings(settings)
    client = client or make_pinecone(settings)
    with _timed(seconds, "index check"):
        report.index_created = ensure_index(client, spec)
        index = client.Index(spec.name)
    with _timed(seconds, "clear"):
        clear_namespace(index, spec.namespace)
        wait_for_count(index, spec.namespace, 0, spec.ready_timeout_seconds)
    store = store or open_vector_store(settings, client)
    with _timed(seconds, "embed+upload"):
        upload_chunks(
            store,
            chunks,
            settings.embedding_batch_size,
            extra_metadata={"embedding_model": settings.embedding_model},
        )
    with _timed(seconds, "verify"):
        report.vector_count = wait_for_count(
            index, spec.namespace, len(chunks), spec.ready_timeout_seconds
        )
    return report


@contextmanager
def _timed(seconds: dict[str, float], stage: str) -> Iterator[None]:
    """Record how long the ``with`` block takes, in seconds, under ``stage``.

    Used by ``run_ingestion`` to fill the report's "Time" line, for example
    "parse+chunk 1.1s, embed+upload 4.2s".
    """
    start = time.perf_counter()
    yield
    seconds[stage] = time.perf_counter() - start
