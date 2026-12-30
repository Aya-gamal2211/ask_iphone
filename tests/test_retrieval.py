"""Tests for the retriever: search, merge, rerank and the fallback.

Fakes stand in for the embeddings, the vector store and the reranker, so no
test touches the network.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from langchain_core.documents import Document

from ask_iphone.retrieval import RERANK_SCORE, VECTOR_SCORE, Retriever


class FakeEmbeddings:
    """Turns each text into a one-number vector and records every request."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(i)] for i in range(len(texts))]


class FakeStore:
    """Returns a fixed result list per query vector, shaped like QdrantVectorStore's:
    no ``Document.id``; the chunk ID is in the metadata, next to Qdrant's ``_id``."""

    def __init__(self, results: dict[float, list[tuple[str, float]]]) -> None:
        self.results = results
        self.ks: list[int] = []
        self.requests = 0

    def similarity_search_with_score_by_vectors(
        self, embeddings: Sequence[list[float]], k: int
    ) -> list[list[tuple[Document, float]]]:
        self.ks.append(k)
        self.requests += 1
        return [
            [
                (
                    Document(
                        page_content=f"text of {cid}",
                        metadata={"chunk_id": cid, "section_path": cid, "_id": cid},
                    ),
                    s,
                )
                for cid, s in self.results.get(embedding[0], [])
            ]
            for embedding in embeddings
        ]


class FakeReranker:
    """Ranks documents by a fixed score table, like FlashrankRerank's output."""

    def __init__(self, scores: dict[str, float], *, fail: bool = False) -> None:
        self.scores = scores
        self.fail = fail
        self.received: list[Document] = []

    def compress_documents(self, documents: Sequence[Document], query: str) -> Sequence[Document]:
        if self.fail:
            raise RuntimeError("quota exceeded")
        self.received = list(documents)
        # FlashrankRerank returns copies without the document ID
        ranked = sorted(documents, key=lambda d: self.scores[d.metadata["chunk_id"]], reverse=True)
        return [
            Document(
                d.page_content,
                metadata={**d.metadata, "relevance_score": self.scores[d.metadata["chunk_id"]]},
            )
            for d in ranked
        ]


def _retriever(store: FakeStore, reranker: FakeReranker | None, top_n: int = 2) -> Retriever:
    return Retriever(store, FakeEmbeddings(), reranker, top_k=8, top_n=top_n)


def _ids(docs: list[Document]) -> list[str]:
    return [d.metadata["chunk_id"] for d in docs]


def test_all_queries_are_embedded_and_searched_in_one_request_each() -> None:
    embeddings = FakeEmbeddings()
    store = FakeStore({})
    Retriever(store, embeddings, None, top_k=8, top_n=2).search(["a", "b", "a", "  "])
    assert embeddings.calls == [["a", "b"]]  # one call; blank and repeated queries skipped
    assert (store.requests, store.ks) == (1, [8])  # one batch search for both vectors


def test_merged_candidates_keep_each_chunk_once_with_its_best_score() -> None:
    store = FakeStore({0.0: [("x", 0.5), ("y", 0.4)], 1.0: [("y", 0.7), ("z", 0.3)]})
    candidates = _retriever(store, None).search(["question", "rephrasing"])
    assert _ids(candidates) == ["y", "x", "z"]
    assert [d.metadata[VECTOR_SCORE] for d in candidates] == [0.7, 0.5, 0.3]
    assert all(d.id == d.metadata["chunk_id"] for d in candidates)


def test_reranker_order_wins_and_keeps_ids_and_metadata() -> None:
    store = FakeStore({0.0: [("x", 0.9), ("y", 0.8), ("z", 0.7)]})
    reranker = FakeReranker({"x": 0.1, "y": 0.6, "z": 0.95})
    result = _retriever(store, reranker).retrieve("question")
    assert result.reranked
    assert _ids(result.top) == ["z", "y"]  # cut to top_n
    assert [d.metadata[RERANK_SCORE] for d in result.top] == [0.95, 0.6]
    assert [d.id for d in result.top] == ["z", "y"]  # ID survives reranking
    assert result.top[0].metadata["section_path"] == "z"  # full metadata restored
    assert result.top[0].metadata[VECTOR_SCORE] == 0.7
    assert set(result.seconds) == {"search", "rerank"}


def test_reranker_receives_only_text_and_chunk_id() -> None:
    store = FakeStore({0.0: [("x", 0.9)]})
    reranker = FakeReranker({"x": 0.5})
    _retriever(store, reranker).retrieve("question")
    assert [d.metadata for d in reranker.received] == [{"chunk_id": "x"}]
    assert reranker.received[0].page_content == "text of x"


@pytest.mark.parametrize("reranker", [None, FakeReranker({}, fail=True)], ids=["off", "failing"])
def test_without_working_reranker_falls_back_to_vector_order(
    reranker: FakeReranker | None,
) -> None:
    store = FakeStore({0.0: [("x", 0.9), ("y", 0.8), ("z", 0.7)]})
    result = _retriever(store, reranker).retrieve("question")
    assert not result.reranked
    assert _ids(result.top) == ["x", "y"]
    assert all(d.metadata[RERANK_SCORE] is None for d in result.top)


def test_no_matches_gives_empty_result_without_calling_the_reranker() -> None:
    reranker = FakeReranker({})
    result = _retriever(FakeStore({}), reranker).retrieve("question")
    assert result.candidates == [] and result.top == []
    assert reranker.received == []
