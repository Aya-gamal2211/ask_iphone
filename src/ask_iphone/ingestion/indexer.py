"""Embed the guide's chunks and upload them to Qdrant.

Run once, offline, by ``scripts/ingest.py``; the chatbot only reads the
collection. Every step receives the client or store it uses, so tests can run
against an in-memory Qdrant and no test touches the network.

Order of a full run:

1. Parse the PDF and chunk it.
2. Recreate the collection: delete it if it exists, then create it empty with
   the embedding model's vector size and cosine distance. No chunk from an
   earlier run survives, and a collection built for another model is replaced.
3. Embed and upload the chunks in batches, with the chunk IDs as point IDs.
4. Count the points and check every chunk arrived. Qdrant applies each write
   before it replies, so one exact count is enough; there is nothing to wait for.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ask_iphone.ingestion.chunker import Chunk, ChunkerConfig, chunk_document
from ask_iphone.ingestion.pdf_parser import parse_pdf

if TYPE_CHECKING:
    from langchain_core.vectorstores import VectorStore
    from qdrant_client import QdrantClient

    from ask_iphone.config import Settings

logger = logging.getLogger(__name__)


class IngestionError(RuntimeError):
    """Raised when ingestion cannot complete safely."""


@dataclass
class IngestReport:
    """What a run did, printed by the ingestion script."""

    source: str
    page_count: int
    chunks: list[Chunk]
    dry_run: bool
    replaced_existing: bool = False
    point_count: int | None = None
    stage_seconds: dict[str, float] = field(default_factory=dict)

    def lines(self) -> list[str]:
        """Return the report as printable lines.

        Covers the source, the chunk count (with how many sections were split
        and how many chunks cross a page break), token statistics, whether an
        existing collection was replaced, the final point count, and the time
        per stage.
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
            state = "replaced the existing one" if self.replaced_existing else "created"
            lines.append(f"Collection:   {state}")
            lines.append(f"Points:       {self.point_count} in the collection")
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


def recreate_collection(client: QdrantClient, name: str, dimension: int) -> bool:
    """Delete the collection if it exists and create it again, empty.

    Args:
        client: Qdrant client with write access.
        name: Collection name.
        dimension: Vector size of the embedding model.

    Returns:
        True if a collection with this name existed and was replaced.
    """
    from qdrant_client.models import Distance, VectorParams

    from ask_iphone.vectorstore import DISTANCE

    existed = client.collection_exists(name)
    if existed:
        client.delete_collection(name)
        logger.info("Deleted the existing collection '%s'", name)
    client.create_collection(
        name, vectors_config=VectorParams(size=dimension, distance=Distance(DISTANCE))
    )
    logger.info("Created collection '%s' (%d dims, %s)", name, dimension, DISTANCE)
    return existed


def upload_chunks(
    store: VectorStore,
    chunks: Sequence[Chunk],
    batch_size: int,
    extra_metadata: dict[str, str] | None = None,
) -> int:
    """Embed and upload the chunks in batches.

    Each chunk becomes a LangChain ``Document`` (``Chunk.to_document``): the
    point's ID is the chunk's stable UUID, its vector is the embedding of
    ``chunk.text`` (breadcrumb + passage), and its payload is the text plus the
    chunk's citation data and ``extra_metadata``.

    Args:
        store: LangChain vector store; it embeds the documents and upserts them.
        chunks: Chunks to upload.
        batch_size: Chunks per embedding request and per upsert.
        extra_metadata: Fields added to every point, such as the embedding model.

    Returns:
        The number of chunks uploaded.
    """
    extra = extra_metadata or {}
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        store.add_documents([chunk.to_document(**extra) for chunk in batch], batch_size=len(batch))
        logger.info("Uploaded %d / %d chunks", start + len(batch), len(chunks))
    return len(chunks)


def verify_count(client: QdrantClient, name: str, expected: int) -> int:
    """Check that the collection holds exactly ``expected`` points.

    Args:
        client: Qdrant client.
        name: Collection name.
        expected: Number of chunks uploaded.

    Returns:
        The point count, equal to ``expected``.

    Raises:
        IngestionError: if the count differs, for example when two chunks
            had the same ID and one overwrote the other.
    """
    count = client.count(name, exact=True).count
    if count != expected:
        raise IngestionError(f"Collection '{name}' holds {count} points; expected {expected}")
    return count


def run_ingestion(
    pdf_path: Path,
    chunker_config: ChunkerConfig,
    *,
    settings: Settings | None = None,
    client: QdrantClient | None = None,
    store: VectorStore | None = None,
    dry_run: bool = False,
) -> IngestReport:
    """Run the whole ingestion and report what it did.

    Args:
        pdf_path: The user guide.
        chunker_config: Chunk size limits.
        settings: Required unless ``dry_run``; supplies the collection and models.
        client: Qdrant client; created from the settings if omitted.
        store: Vector store; opened from the settings if omitted.
        dry_run: Parse and chunk only, with no API calls and no keys needed.

    Returns:
        The run's report.

    Raises:
        IngestionError: if a step cannot complete. The collection is only
            touched after the PDF has been chunked successfully.
    """
    seconds: dict[str, float] = {}
    with _timed(seconds, "parse+chunk"):
        source, page_count, chunks = prepare_chunks(pdf_path, chunker_config)
    report = IngestReport(source, page_count, chunks, dry_run, stage_seconds=seconds)
    if dry_run:
        return report
    if settings is None:
        raise IngestionError("settings are required for a full run")

    from ask_iphone.vectorstore import make_qdrant, open_vector_store

    name = settings.qdrant_collection
    client = client or make_qdrant(settings)
    with _timed(seconds, "recreate"):
        report.replaced_existing = recreate_collection(client, name, settings.embedding_dim)
    store = store or open_vector_store(settings, client)
    with _timed(seconds, "embed+upload"):
        upload_chunks(
            store,
            chunks,
            settings.embedding_batch_size,
            extra_metadata={"embedding_model": settings.embedding_model},
        )
    with _timed(seconds, "verify"):
        report.point_count = verify_count(client, name, len(chunks))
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
