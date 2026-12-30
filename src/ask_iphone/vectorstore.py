"""Connections to OpenAI embeddings and the Qdrant collection.

Shared by the ingestion script and the chatbot, so both sides always use the
same embedding model, vector size, collection and distance. If they ever
differed, questions would be compared with vectors from another model and
retrieval would silently return unrelated chunks.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore

if TYPE_CHECKING:  # imported lazily: these libraries are slow to import
    from langchain_openai import OpenAIEmbeddings
    from qdrant_client import QdrantClient

    from ask_iphone.config import Settings

# Cosine similarity: Qdrant returns it as the score, from -1 to 1, higher is
# more similar. OpenAI embeddings have length 1, so dot product would give the
# same numbers; cosine is the distance LangChain's Qdrant store expects.
DISTANCE = "Cosine"


class CollectionMismatchError(RuntimeError):
    """Raised when the collection's vectors do not match the embedding settings."""


class GuideVectorStore(QdrantVectorStore):
    """LangChain's Qdrant store, plus one search request for several vectors.

    The graph searches with the question and its rephrasings. LangChain's
    ``similarity_search_with_score_by_vector`` makes two round trips per
    vector (a collection check, then the search); to a distant cluster that
    is about 0.6 s each. This sends every vector in one batch request.
    """

    def similarity_search_with_score_by_vectors(
        self, embeddings: Sequence[list[float]], k: int
    ) -> list[list[tuple[Document, float]]]:
        """Return the ``k`` nearest chunks of each vector, in one request.

        Args:
            embeddings: Query vectors.
            k: Results per vector.

        Returns:
            One list per vector, in the same order, of (document, cosine score)
            pairs, best first; documents are built exactly as LangChain builds
            them for a single search.
        """
        from qdrant_client.models import QueryRequest

        if not embeddings:
            return []
        responses = self.client.query_batch_points(
            collection_name=self.collection_name,
            requests=[
                QueryRequest(query=list(vector), limit=k, with_payload=True)
                for vector in embeddings
            ],
        )
        return [
            [
                (
                    self._document_from_point(
                        point,
                        self.collection_name,
                        self.content_payload_key,
                        self.metadata_payload_key,
                    ),
                    point.score,
                )
                for point in response.points
            ]
            for response in responses
        ]


def make_embeddings(settings: Settings) -> OpenAIEmbeddings:
    """Create the embedding model used for both chunks and questions.

    Args:
        settings: Supplies the model name, vector size, key, timeout and retries.

    Returns:
        A LangChain embeddings object. The OpenAI client retries on rate
        limits and timeouts by itself, up to ``llm_max_retries`` times.
    """
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        dimensions=settings.embedding_dim,
        api_key=settings.openai_api_key,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        chunk_size=settings.embedding_batch_size,
    )


def make_qdrant(settings: Settings) -> QdrantClient:
    """Create the Qdrant Cloud client.

    No request is sent here; the first call that needs the cluster connects.

    Args:
        settings: Supplies the cluster URL, API key and request timeout.

    Returns:
        A client for managing collections and reading and writing points.
    """
    from qdrant_client import QdrantClient

    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value(),
        timeout=settings.qdrant_timeout_seconds,
        # langchain-qdrant 1.2.0 caps the client below 1.16, while Qdrant Cloud
        # runs newer servers. The REST API is backward compatible and every call
        # used here (collections, upsert, query_points, count) predates 1.15, so
        # skip the version check: it only warns and costs an extra request.
        check_compatibility=False,
    )


def check_collection(client: QdrantClient, name: str, dimension: int) -> None:
    """Check that the collection holds vectors of the expected size and distance.

    A collection built with another embedding model would accept the search
    but return unrelated chunks, so a mismatch is refused instead.

    Args:
        client: Qdrant client.
        name: Collection name.
        dimension: Vector size of the embedding model.

    Raises:
        CollectionMismatchError: if the collection uses named vectors or
            another size or distance.
        qdrant_client.http.exceptions.UnexpectedResponse: if it does not exist.
    """
    vectors = client.get_collection(collection_name=name).config.params.vectors
    size = getattr(vectors, "size", None)
    distance = getattr(getattr(vectors, "distance", None), "value", None)
    if (size, distance) != (dimension, DISTANCE):
        raise CollectionMismatchError(
            f"Collection '{name}' has vectors of size {size} and distance {distance}, "
            f"but the settings need {dimension} and {DISTANCE}. Re-run the ingestion, "
            "or set QDRANT_COLLECTION to the collection that was ingested."
        )


def open_vector_store(settings: Settings, client: QdrantClient | None = None) -> GuideVectorStore:
    """Open the guide's collection as a LangChain vector store.

    The collection is checked first with ``check_collection``, so a wrong
    collection fails at startup instead of returning unrelated chunks later.
    LangChain's own check is turned off: it would embed a dummy text with
    OpenAI just to learn the vector size, which the settings already give.

    Args:
        settings: Supplies the collection name and embedding settings.
        client: An existing Qdrant client to reuse; one is created if omitted.

    Returns:
        A vector store whose documents carry the chunk metadata, with the
        passage (breadcrumb + text) in ``page_content``.

    Raises:
        CollectionMismatchError: if the collection does not match the settings.
    """
    from qdrant_client.models import Distance

    client = client or make_qdrant(settings)
    check_collection(client, settings.qdrant_collection, settings.embedding_dim)
    return GuideVectorStore(
        client=client,
        collection_name=settings.qdrant_collection,
        embedding=make_embeddings(settings),
        distance=Distance(DISTANCE),
        validate_collection_config=False,
    )
