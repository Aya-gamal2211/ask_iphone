"""Tests for the conversation graph, with a scripted LLM and retriever (no network)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from openai import LengthFinishReasonError
from openai.types.chat import ChatCompletion

from ask_iphone import prompts
from ask_iphone.graph import (
    Answer,
    GraphConfig,
    Rewrite,
    ask,
    build_graph,
    renumber_citations,
    turn_config,
)
from ask_iphone.retrieval import RetrievalResult

# --- Fakes ----------------------------------------------------------------------


class FakeLLM:
    """Returns scripted structured outputs, one per call, and records the prompts.

    A scripted exception is raised instead of returned.
    """

    def __init__(self, rewrites: list[Rewrite], answers: list[Answer | Exception]) -> None:
        self.scripts: dict[type, list[Any]] = {Rewrite: list(rewrites), Answer: list(answers)}
        self.calls: dict[type, list[list[Any]]] = {Rewrite: [], Answer: []}

    def with_structured_output(self, schema: type, **kwargs: Any) -> RunnableLambda:
        def run(messages: list[Any]) -> Any:
            self.calls[schema].append(messages)
            result = self.scripts[schema].pop(0)
            if isinstance(result, Exception):
                raise result
            return result

        return RunnableLambda(run)


class FakeRetriever:
    """Returns the next scripted list of (section, rerank score) chunks."""

    def __init__(self, *results: list[tuple[str, float]], reranked: bool = True) -> None:
        self.results = list(results)
        self.reranked = reranked
        self.calls: list[tuple[str, list[str]]] = []

    def retrieve(self, question: str, queries: Sequence[str] = ()) -> RetrievalResult:
        self.calls.append((question, list(queries)))
        chunks = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        docs = [
            Document(
                page_content=f"{section} text",
                metadata={
                    "chunk_id": f"id-{i}",
                    "section_path": section,
                    "page_start": 10 + i,
                    "page_end": 10 + i + (i == 1),
                    "rerank_score": score if self.reranked else None,
                    "vector_score": score,
                },
            )
            for i, (section, score) in enumerate(chunks)
        ]
        return RetrievalResult(docs, docs, self.reranked, {})


GOOD = [("Basics > Security > Touch ID sensor", 0.99), ("Basics > Security > Passcode", 0.7)]
WEAK = [("Weather", 0.02)]


def rewrite(question: str = "How do I set up Touch ID?", kind: str = "question") -> Rewrite:
    return Rewrite(
        kind=kind,  # type: ignore[arg-type]
        standalone_question=question,
        search_queries=["touch id", "fingerprint", "x"],
    )


def answer(text: str, cited: list[str], answerable: bool = True) -> Answer:
    evidence = "[S1] quoted text" if answerable else ""
    return Answer(evidence=evidence, answerable=answerable, answer=text, cited_sources=cited)


def graph(llm: FakeLLM, retriever: FakeRetriever, **config: Any) -> Any:
    return build_graph(llm, retriever, GraphConfig(**config))  # type: ignore[arg-type]


# --- Answer path ----------------------------------------------------------------


def test_answer_cites_sections_and_pages_from_metadata() -> None:
    llm = FakeLLM([rewrite()], [answer("Go to Settings > Touch ID [S2]. Then scan [S1].", ["S1"])])
    retriever = FakeRetriever(GOOD)
    reply = ask(graph(llm, retriever), "t1", "How do I set up Touch ID?")

    assert not reply.declined
    assert reply.answer == "Go to Settings > Touch ID [1]. Then scan [2]."
    assert [(c["number"], c["section_path"], c["pages"]) for c in reply.citations] == [
        (1, "Basics > Security > Passcode", "pp. 11-12"),
        (2, "Basics > Security > Touch ID sensor", "p. 10"),
    ]
    # the search used the standalone question and at most query_expansions rephrasings
    assert retriever.calls == [("How do I set up Touch ID?", ["touch id", "fingerprint"])]
    # the answer prompt holds the labelled sources and the rules
    system, user = llm.calls[Answer][0]
    assert system.content == prompts.ANSWER_SYSTEM
    assert "[S1] Basics > Security > Touch ID sensor (p. 10)" in user.content


def test_unknown_labels_are_dropped_and_listed_only_labels_kept() -> None:
    text, citations = renumber_citations(
        "Press the button [S9]. Hold it [S2, S1].", ["S1", "S2", "S3"], _sources(3)
    )
    assert text == "Press the button. Hold it [1, 2]."
    assert [c["section_path"] for c in citations] == ["Section 2", "Section 1", "Section 3"]


# --- Decline paths --------------------------------------------------------------


def test_weak_retrieval_retries_once_with_other_words_then_declines() -> None:
    llm = FakeLLM([rewrite("Price?"), rewrite("iPhone 5s price")], [])
    retriever = FakeRetriever(WEAK)
    reply = ask(graph(llm, retriever, max_retrieval_retries=1), "t1", "Price?")

    assert reply.declined
    assert reply.answer == prompts.DECLINE
    assert reply.citations == []
    assert len(retriever.calls) == 2
    assert prompts.RETRY_HINT in llm.calls[Rewrite][1][0].content  # second rewrite was told
    assert llm.calls[Answer] == []  # no answer call on a hopeless turn


def test_retry_that_finds_good_chunks_answers() -> None:
    llm = FakeLLM([rewrite(), rewrite()], [answer("Use the sensor [S1].", ["S1"])])
    reply = ask(graph(llm, FakeRetriever(WEAK, GOOD)), "t1", "fingerprint unlock?")
    assert not reply.declined
    assert reply.answer == "Use the sensor [1]."


@pytest.mark.parametrize(
    "draft",
    [
        answer("", [], answerable=False),  # the model says the sources do not answer it
        answer("Android apps come from Google Play.", []),  # no citation at all
        answer("See the manual [S7].", ["S7"]),  # only labels that do not exist
    ],
)
def test_answer_without_valid_support_is_declined(draft: Answer) -> None:
    llm = FakeLLM([rewrite()], [draft])
    reply = ask(graph(llm, FakeRetriever(GOOD)), "t1", "question")
    assert reply.declined
    assert reply.answer == prompts.DECLINE


def test_vector_threshold_is_used_when_reranking_did_not_run() -> None:
    llm = FakeLLM([rewrite()], [answer("Yes [S1].", ["S1"])])
    retriever = FakeRetriever([("Basics", 0.4)], reranked=False)
    reply = ask(graph(llm, retriever, min_rerank_score=0.5, min_vector_score=0.3), "t1", "q")
    assert not reply.declined  # 0.4 is below the rerank threshold but above the vector one


# --- Memory ---------------------------------------------------------------------


def test_follow_up_sees_earlier_turns_and_threads_are_separate() -> None:
    llm = FakeLLM(
        [rewrite(), rewrite("Can Touch ID buy apps?"), rewrite("Hi")],
        [answer("Scan [S1].", ["S1"]), answer("Yes [S1].", ["S1"]), answer("Ok [S1].", ["S1"])],
    )
    g = graph(llm, FakeRetriever(GOOD))
    ask(g, "alice", "How do I set up Touch ID?")
    reply = ask(g, "alice", "Can it buy apps?")
    ask(g, "bob", "Hi")

    assert reply.standalone_question == "Can Touch ID buy apps?"
    second = [m.content for m in llm.calls[Rewrite][1][1:]]
    assert second == ["How do I set up Touch ID?", "Scan [1].", "Can it buy apps?"]
    third = [m.content for m in llm.calls[Rewrite][2][1:]]
    assert third == ["Hi"]  # bob's thread does not see alice's


def test_memory_keeps_only_the_last_turns() -> None:
    turns = 4
    llm = FakeLLM([rewrite()] * turns, [answer(f"A{i} [S1].", ["S1"]) for i in range(turns)])
    g = graph(llm, FakeRetriever(GOOD), memory_window_turns=2)
    for i in range(turns):
        ask(g, "t1", f"Q{i}")

    messages = g.get_state({"configurable": {"thread_id": "t1"}}).values["messages"]
    assert [m.content for m in messages] == ["Q2", "A2 [1].", "Q3", "A3 [1]."]


# --- Helpers --------------------------------------------------------------------


def _sources(count: int) -> list[Any]:
    return [
        {
            "label": f"S{i}",
            "chunk_id": f"id-{i}",
            "text": "t",
            "section_path": f"Section {i}",
            "page_start": i,
            "page_end": i,
            "score": 0.9,
        }
        for i in range(1, count + 1)
    ]


def test_answer_cut_off_at_token_limit_declines_instead_of_failing() -> None:
    cut_off = LengthFinishReasonError(completion=ChatCompletion.model_construct(usage=None))
    llm = FakeLLM([rewrite()], [cut_off])
    reply = ask(graph(llm, FakeRetriever(GOOD)), "t", "How do I set up Touch ID?")
    assert reply.declined
    assert reply.answer == prompts.DECLINE and not reply.citations


def test_rewrite_uses_its_own_model_when_given() -> None:
    main = FakeLLM([], [answer("Press the Home button [S1].", ["S1"])])
    small = FakeLLM([rewrite()], [])
    g = build_graph(main, FakeRetriever(GOOD), GraphConfig(), rewrite_llm=small)  # type: ignore[arg-type]
    reply = ask(g, "t", "How do I set up Touch ID?")
    assert len(small.calls[Rewrite]) == 1 and not small.calls[Answer]
    assert len(main.calls[Answer]) == 1 and not main.calls[Rewrite]
    assert not reply.declined


# --- Small talk -----------------------------------------------------------------


@pytest.mark.parametrize("kind", ["greeting", "thanks", "goodbye", "about"])
def test_small_talk_gets_a_fixed_reply_without_searching(kind: str) -> None:
    llm = FakeLLM([rewrite("hello", kind=kind)], [])
    retriever = FakeRetriever(GOOD)
    reply = ask(graph(llm, retriever), "t", "hello")
    assert reply.answer == prompts.SMALLTALK[kind]
    assert reply.kind == kind and not reply.citations and not reply.declined
    assert not retriever.calls and not llm.calls[Answer]


def test_question_after_small_talk_is_answered_in_the_same_thread() -> None:
    llm = FakeLLM(
        [rewrite("hi", kind="greeting"), rewrite()],
        [answer("Open Settings > Touch ID [S1].", ["S1"])],
    )
    g = graph(llm, FakeRetriever(GOOD))
    ask(g, "t", "hi")
    reply = ask(g, "t", "How do I set up Touch ID?")
    assert reply.kind == "question" and reply.citations
    # The rewrite saw the greeting turn and its reply as history.
    assert len(llm.calls[Rewrite][1]) == 4  # system + hi + reply + question


def test_retry_is_never_routed_to_small_talk() -> None:
    llm = FakeLLM(
        [rewrite(), rewrite("thanks", kind="thanks")],
        [answer("Use Settings [S1].", ["S1"])],
    )
    retriever = FakeRetriever(WEAK, GOOD)
    reply = ask(graph(llm, retriever), "t", "How do I set up Touch ID?")
    assert reply.kind == "question" and len(retriever.calls) == 2 and reply.citations


def test_turn_config_names_the_run_and_groups_it_by_thread() -> None:
    config = turn_config("chat-1")
    assert config["configurable"] == {"thread_id": "chat-1"}
    assert config["run_name"] == "chat turn"
    assert config["metadata"] == {"thread_id": "chat-1"}
