"""Find the chunks that answer a question: vector search, then reranking.

Two stages, because each model is good at a different half of the job:

1. **Vector search (fast, broad).** The question and every chunk were turned
   into vectors separately, so Qdrant can compare the question with all
   chunks in milliseconds. It finds chunks about the right topic, but it
   never reads the question and a chunk together, so the order is rough.
2. **Reranking (slow, precise).** A FlashRank cross-encoder (``RERANK_MODEL``),
   run locally on the CPU, reads the question
   and one candidate together and scores how well that chunk answers it
   (0 to 1). It runs on the few candidates only, and its
   scores also separate "answered by the guide" from "not in the guide" far
   better than vector scores, which the graph uses to decide when to decline.

Several search queries (the question and its rephrasings, from the graph's
rewrite step) are embedded in one request, searched separately and merged.
If reranking is turned off or fails, the best candidates by vector score are
returned instead, flagged so the graph knows which scores it is reading.

With LangSmith tracing on, ``search`` and ``rerank`` appear as their own runs
under the graph's ``retrieve`` step, with the candidates and their scores;
with tracing off, ``@traceable`` does nothing.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from langchain_core.documents import Document
from langsmith import traceable

if TYPE_CHECKING:
    from ask_iphone.config import Settings

logger = logging.getLogger(__name__)

CHUNK_ID = "chunk_id"  # metadata keys the retriever adds to every document
VECTOR_SCORE = "vector_score"
RERANK_SCORE = "rerank_score"
_RERANKER_SCORE = "relevance_score"  # the key FlashrankRerank writes its score to


# --- Interfaces of the LangChain objects used here ---------------------------


class EmbeddingsLike(Protocol):
    """The part of ``OpenAIEmbeddings`` used here."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed several texts in one request."""
        ...


class StoreLike(Protocol):
    """The part of ``GuideVectorStore`` used here."""

    def similarity_search_with_score_by_vectors(
        self, embeddings: Sequence[list[float]], k: int
    ) -> list[list[tuple[Document, float]]]:
        """Return the ``k`` nearest chunks of each vector, in one request."""
        ...


class RerankerLike(Protocol):
    """The part of ``FlashrankRerank`` used here."""

    def compress_documents(self, documents: Sequence[Document], query: str) -> Sequence[Document]:
        """Return the best documents, best first, with ``relevance_score`` in metadata."""
        ...


# --- Result -------------------------------------------------------------------


@dataclass(frozen=True)
class RetrievalResult:
    """What one retrieval found.

    Attributes:
        candidates: Every chunk the vector search found, merged across the
            queries, best vector score first.
        top: The chunks to answer from, best first (at most ``rerank_top_n``).
        reranked: True if ``top`` is in reranker order with ``rerank_score``
            set; False if it fell back to vector order.
        seconds: Time spent, by stage: "search" and "rerank".
    """

    candidates: list[Document]
    top: list[Document]
    reranked: bool
    seconds: dict[str, float]


# --- Construction -------------------------------------------------------------


def make_reranker(settings: Settings) -> RerankerLike | None:
    """Create the local FlashRank reranker, or None if reranking is turned off.

    Loading the model takes about a second, so create the reranker once per
    process, not once per question. The model files are read from
    ``rerank_model_dir``; if they are missing, FlashRank downloads them there
    first (the Docker build does this, so the container never downloads).
    Question + passage are cut at ``rerank_max_tokens``; fewer tokens are
    faster, but the reranker then never reads the end of long chunks.

    Args:
        settings: Supplies ``rerank_enabled``, the model, its folder, the
            token limit and ``rerank_top_n``.

    Returns:
        The reranker, or None when ``RERANK_ENABLED`` is false.
    """
    if not settings.rerank_enabled:
        return None
    from flashrank import Ranker
    from langchain_community.document_compressors import FlashrankRerank

    ranker = Ranker(
        model_name=settings.rerank_model,
        cache_dir=settings.rerank_model_dir,
        max_length=settings.rerank_max_tokens,
        log_level="WARNING",
    )
    return FlashrankRerank(client=ranker, model=settings.rerank_model, top_n=settings.rerank_top_n)


class Retriever:
    """Vector search over the guide's index, followed by reranking."""

    def __init__(
        self,
        store: StoreLike,
        embeddings: EmbeddingsLike,
        reranker: RerankerLike | None,
        *,
        top_k: int,
        top_n: int,
    ) -> None:
        """Keep the connections and limits.

        Args:
            store: The guide's vector store.
            embeddings: The same embedding model the chunks were indexed with.
            reranker: The reranker, or None to rank by vector score only.
            top_k: Chunks fetched from Qdrant per query.
            top_n: Chunks kept for answering.
        """
        self._store = store
        self._embeddings = embeddings
        self._reranker = reranker
        self._top_k = top_k
        self._top_n = top_n

    @classmethod
    def from_settings(cls, settings: Settings) -> Retriever:
        """Open the store, the embeddings and the reranker from the settings."""
        from ask_iphone.vectorstore import make_embeddings, open_vector_store

        return cls(
            open_vector_store(settings),
            make_embeddings(settings),
            make_reranker(settings),
            top_k=settings.retrieval_top_k,
            top_n=settings.rerank_top_n,
        )

    def retrieve(self, question: str, queries: Sequence[str] = ()) -> RetrievalResult:
        """Search with every query, then rerank the candidates against the question.

        Args:
            question: The standalone question; the reranker scores against it.
            queries: Extra search queries, such as rephrasings of the
                question. The question itself is always searched too.

        Returns:
            The candidates, the chunks to answer from and the time per stage.
        """
        seconds: dict[str, float] = {}
        start = time.perf_counter()
        candidates = self.search([question, *queries])
        seconds["search"] = time.perf_counter() - start

        start = time.perf_counter()
        top, reranked = self.rerank(question, candidates)
        seconds["rerank"] = time.perf_counter() - start
        return RetrievalResult(candidates, top, reranked, seconds)

    @traceable(run_type="retriever", name="vector search")
    def search(self, queries: Sequence[str]) -> list[Document]:
        """Find the nearest chunks for each query and merge them.

        1. Embed every query in one request (one round trip instead of one
           per query).
        2. Ask Qdrant for the ``top_k`` nearest chunks of every vector, in
           one batch request.
        3. Merge by chunk ID: a chunk found by several queries appears once,
           with its best score.

        Each returned document carries ``chunk_id`` and ``vector_score`` in
        its metadata.

        Args:
            queries: Search queries; blank and repeated ones are skipped.

        Returns:
            The merged chunks, best vector score first.
        """
        unique = list(dict.fromkeys(q.strip() for q in queries if q.strip()))
        if not unique:
            return []
        best: dict[str, Document] = {}
        vectors = self._embeddings.embed_documents(unique)
        for results in self._store.similarity_search_with_score_by_vectors(vectors, self._top_k):
            for doc, score in results:
                chunk_id = doc.metadata.get(CHUNK_ID) or doc.id or ""
                known = best.get(chunk_id)
                if known is None or score > known.metadata[VECTOR_SCORE]:
                    best[chunk_id] = _with_metadata(doc, chunk_id, {VECTOR_SCORE: score})
        return sorted(best.values(), key=lambda d: d.metadata[VECTOR_SCORE], reverse=True)

    @traceable(run_type="chain", name="rerank")
    def rerank(self, question: str, candidates: list[Document]) -> tuple[list[Document], bool]:
        """Keep the ``top_n`` candidates that best answer the question.

        The reranker receives a light copy of each candidate (its text and
        chunk ID only) and its results are matched back to the full
        documents by chunk ID. ``FlashrankRerank`` returns new documents
        without the document ID, which the citation check needs.

        If there is no reranker, or it fails (for example the model files are
        damaged), the best candidates by vector score are
        returned instead and a warning is logged: a slightly weaker answer
        is better than no answer.

        Args:
            question: The standalone question.
            candidates: Output of ``search``.

        Returns:
            The chunks to answer from, best first, each with ``rerank_score``
            (None in the fallback), and whether the reranker was used.
        """
        if not candidates:
            return [], self._reranker is not None
        if self._reranker is None:
            return self._by_vector_score(candidates), False
        light = [
            Document(page_content=d.page_content, metadata={CHUNK_ID: d.metadata[CHUNK_ID]})
            for d in candidates
        ]
        try:
            results = self._reranker.compress_documents(light, question)
        except Exception:  # any reranker failure: degrade to vector order, never break the turn
            logger.warning("Reranking failed; using vector-score order", exc_info=True)
            return self._by_vector_score(candidates), False
        by_id = {d.metadata[CHUNK_ID]: d for d in candidates}
        top = [
            _with_metadata(
                by_id[r.metadata[CHUNK_ID]],
                None,
                {RERANK_SCORE: float(r.metadata[_RERANKER_SCORE])},  # numpy float -> float
            )
            for r in results[: self._top_n]
        ]
        return top, True

    def _by_vector_score(self, candidates: list[Document]) -> list[Document]:
        """The fallback order: the first ``top_n`` candidates, marked as not reranked."""
        return [_with_metadata(d, None, {RERANK_SCORE: None}) for d in candidates[: self._top_n]]


def _with_metadata(doc: Document, chunk_id: str | None, extra: dict[str, Any]) -> Document:
    """Return a copy of the document with extra metadata (the original is not changed).

    Args:
        doc: The document to copy.
        chunk_id: Also stored as ``chunk_id`` in the metadata, if given.
        extra: Further fields to add, such as a score.
    """
    metadata = {**doc.metadata, **extra}
    if chunk_id is not None:
        metadata[CHUNK_ID] = chunk_id
    return Document(
        id=doc.id or metadata.get(CHUNK_ID), page_content=doc.page_content, metadata=metadata
    )
