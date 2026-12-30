"""The conversation graph: rewrite, retrieve, grade, answer, check citations.

One user turn runs through these nodes (LangGraph), and each shows up as its
own step in a LangSmith trace:

    rewrite -> retrieve -> grade --ok------> generate -> check_citations --ok--> finish
                 ^           |                                 |
                 +--retry----+--too weak, retries used--> decline <--not answerable / no cites

1. **rewrite** (LLM): turn the latest message into a standalone question
   (resolving "it" from earlier turns) plus a few search rephrasings.
2. **retrieve**: vector search with all of them, then rerank (``Retriever``).
3. **grade** (code): if even the best chunk scores below the threshold, the
   guide almost certainly does not cover the question: retry the rewrite once
   with other words, then decline. No LLM call is spent on hopeless turns.
4. **generate** (LLM, structured output): answer only from the numbered
   sources, cite them as [S1], or say it is not answerable.
5. **check_citations** (code): keep only labels that exist, renumber them
   [1], [2]... and build each citation (section, pages) from the chunk's
   metadata, never from model text. No valid citation means decline.
6. **decline**: the fixed reply from ``prompts.DECLINE``.
7. **finish**: add the reply to the conversation and keep only the last
   ``memory_window_turns`` turns (bounded memory).

Conversation memory is kept per ``thread_id`` by the checkpointer.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from openai import LengthFinishReasonError
from pydantic import BaseModel, Field

from ask_iphone import prompts
from ask_iphone.retrieval import RERANK_SCORE, VECTOR_SCORE, RetrievalResult

if TYPE_CHECKING:
    from langchain_core.documents import Document
    from langchain_core.language_models import BaseChatModel
    from langgraph.graph.state import CompiledStateGraph

    from ask_iphone.config import Settings

logger = logging.getLogger(__name__)

# Matches one citation group: [S1], [S1, S3] or [S1][S2] (each bracket separately).
_CITE_GROUP = re.compile(r"\[\s*(S\d+(?:\s*,\s*S\d+)*)\s*\]")


# --- Structured outputs ---------------------------------------------------------


Kind = Literal["question", "greeting", "thanks", "goodbye", "about"]


class Rewrite(BaseModel):
    """What the rewrite step returns."""

    kind: Kind = Field(
        description="about for questions about the assistant itself; greeting, thanks or "
        "goodbye for small talk; question for any other request.",
    )
    standalone_question: str = Field(
        description="The latest message, understandable without the conversation."
    )
    search_queries: list[str] = Field(
        description="Short rephrasings using the guide's likely wording."
    )


class Answer(BaseModel):
    """What the answer step returns.

    ``evidence`` comes first so the model looks for supporting text before it
    decides whether the question is answerable.
    """

    evidence: str = Field(
        description="One or two sentences (at most 40 words) copied from the sources that "
        "answer the question asked, or part of it, with their labels; empty if none."
    )
    answerable: bool = Field(
        description="True only if the sources answer the question asked, not just a related topic."
    )
    answer: str = Field(description="The answer with [S1]-style citations; empty if not.")
    cited_sources: list[str] = Field(description="Every source label used, e.g. ['S1', 'S3'].")


# --- State ----------------------------------------------------------------------


class Source(TypedDict):
    """One retrieved chunk, as the answer step sees it."""

    label: str  # "S1", "S2"... in rank order
    chunk_id: str
    text: str
    section_path: str
    page_start: int
    page_end: int
    score: float | None  # rerank score, or vector score when not reranked


class Citation(TypedDict):
    """One entry of the reply's source list, built from chunk metadata."""

    number: int  # the [n] used in the answer text
    section_path: str
    page_start: int
    page_end: int
    pages: str  # "p. 38" or "pp. 79-80"


class State(TypedDict, total=False):
    """The graph's state. ``messages`` persists per thread; the rest is per turn."""

    messages: Annotated[list[AnyMessage], add_messages]
    kind: Kind  # "question", or the small-talk type answered with a fixed reply
    standalone_question: str
    search_queries: list[str]
    sources: list[Source]
    reranked: bool
    attempts: int  # rewrites done this turn
    draft: dict[str, Any] | None  # Answer.model_dump(): plain data for the checkpointer
    answer: str
    citations: list[Citation]
    declined: bool


# Per-turn fields, cleared at the start of every turn (``messages`` is kept).
_TURN_RESET: dict[str, Any] = {
    "kind": "question",
    "standalone_question": "",
    "search_queries": [],
    "sources": [],
    "reranked": False,
    "attempts": 0,
    "draft": None,
    "answer": "",
    "citations": [],
    "declined": False,
}


class RetrieverLike(Protocol):
    """The part of ``Retriever`` used here."""

    def retrieve(self, question: str, queries: Sequence[str] = ()) -> RetrievalResult:
        """Search with every query, then rerank against the question."""
        ...


@dataclass(frozen=True)
class GraphConfig:
    """The limits the graph uses, read from the settings."""

    query_expansions: int = 2
    min_rerank_score: float = 0.5
    min_vector_score: float = 0.3
    max_retrieval_retries: int = 1
    memory_window_turns: int = 6

    @classmethod
    def from_settings(cls, settings: Settings) -> GraphConfig:
        """Read the graph's limits from the application settings."""
        return cls(
            query_expansions=settings.query_expansions,
            min_rerank_score=settings.min_rerank_score,
            min_vector_score=settings.min_vector_score,
            max_retrieval_retries=settings.max_retrieval_retries,
            memory_window_turns=settings.memory_window_turns,
        )


# --- Graph ----------------------------------------------------------------------


def make_chat_model(
    settings: Settings, model: str | None = None, max_tokens: int | None = None
) -> BaseChatModel:
    """Create an OpenAI chat model, pinned to a dated snapshot, at temperature 0.

    ``model`` overrides ``settings.chat_model``; the rewrite step passes
    ``settings.rewrite_model`` here. ``max_tokens`` overrides
    ``settings.chat_max_tokens``; the answer model passes
    ``settings.answer_max_tokens``.
    """
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model or settings.chat_model,
        temperature=settings.chat_temperature,
        max_tokens=max_tokens or settings.chat_max_tokens,
        api_key=settings.openai_api_key,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )


def build_graph(
    llm: BaseChatModel,
    retriever: RetrieverLike,
    config: GraphConfig | None = None,
    checkpointer: Any | None = None,
    rewrite_llm: BaseChatModel | None = None,
) -> CompiledStateGraph:
    """Build and compile the conversation graph.

    Args:
        llm: Chat model; must support structured output.
        retriever: Search and rerank over the guide.
        config: Thresholds, retries and memory size; defaults if omitted.
        checkpointer: Stores each thread's messages; in memory if omitted.
        rewrite_llm: Model for the rewrite step only; ``llm`` if omitted.

    Returns:
        The compiled graph. Invoke it with ``ask``.
    """
    cfg = config or GraphConfig()
    # run_name labels the model calls in LangSmith traces.
    rewriter = (
        (rewrite_llm or llm)
        .with_structured_output(Rewrite, method="json_schema", strict=True)
        .with_config(run_name="rewrite model")
    )
    answerer = llm.with_structured_output(Answer, method="json_schema", strict=True).with_config(
        run_name="answer model"
    )

    def rewrite(state: State) -> dict[str, Any]:
        """Make the standalone question and search queries from the conversation."""
        attempts = state.get("attempts", 0)
        system = prompts.REWRITE_SYSTEM.format(
            count=cfg.query_expansions,
            retry_hint=prompts.RETRY_HINT if attempts else "",
        )
        result = Rewrite.model_validate(
            rewriter.invoke([SystemMessage(system), *state["messages"]])
        )
        queries = [q for q in result.search_queries if q.strip()][: cfg.query_expansions]
        return {
            # Only the first rewrite may route to small talk; a retry is always a question.
            "kind": result.kind if attempts == 0 else "question",
            "standalone_question": result.standalone_question.strip() or _last_question(state),
            "search_queries": queries,
            "attempts": attempts + 1,
        }

    def after_rewrite(state: State) -> Literal["retrieve", "smalltalk"]:
        """Send small talk to its fixed reply; everything else is searched."""
        return "retrieve" if state.get("kind", "question") == "question" else "smalltalk"

    def smalltalk(state: State) -> dict[str, Any]:
        """Reply to a greeting, thanks or goodbye without searching the guide."""
        return {"answer": prompts.SMALLTALK[state["kind"]], "citations": [], "declined": False}

    def retrieve(state: State) -> dict[str, Any]:
        """Search with the standalone question and its rephrasings, then rerank."""
        result = retriever.retrieve(state["standalone_question"], state["search_queries"])
        return {
            "sources": [_to_source(i, doc, result.reranked) for i, doc in enumerate(result.top)],
            "reranked": result.reranked,
        }

    def grade(state: State) -> Literal["generate", "rewrite", "decline"]:
        """Route on the best chunk's score: answer, retry with other words, or decline."""
        sources = state["sources"]
        threshold = cfg.min_rerank_score if state["reranked"] else cfg.min_vector_score
        if sources and (sources[0]["score"] or 0.0) >= threshold:
            return "generate"
        if state["attempts"] <= cfg.max_retrieval_retries:
            return "rewrite"
        return "decline"

    def generate(state: State) -> dict[str, Any]:
        """Answer from the numbered sources only, with [S1]-style citations."""
        blocks = "\n\n".join(
            prompts.SOURCE_BLOCK.format(
                label=s["label"],
                section_path=s["section_path"],
                pages=_pages(s["page_start"], s["page_end"]),
                text=s["text"],
            )
            for s in state["sources"]
        )
        user = prompts.ANSWER_USER.format(question=state["standalone_question"], sources=blocks)
        try:
            result = answerer.invoke([SystemMessage(prompts.ANSWER_SYSTEM), HumanMessage(user)])
        except LengthFinishReasonError:
            # The reply hit the output cap mid-JSON and cannot be parsed:
            # decline (no draft) rather than fail the whole turn.
            logger.warning("Answer cut off at the output token limit; declining")
            return {"draft": None}
        return {"draft": Answer.model_validate(result).model_dump()}

    def check_citations(state: State) -> dict[str, Any]:
        """Keep valid citations only, renumber them and attach section and pages."""
        draft = Answer.model_validate(state["draft"]) if state.get("draft") else None
        if draft is None or not draft.answerable or not draft.answer.strip():
            return {"declined": True}
        answer, citations = renumber_citations(draft.answer, draft.cited_sources, state["sources"])
        if not citations:
            return {"declined": True}
        return {"answer": answer, "citations": citations, "declined": False}

    def after_check(state: State) -> Literal["finish", "decline"]:
        """Decline when the check found nothing citable."""
        return "decline" if state["declined"] else "finish"

    def decline(state: State) -> dict[str, Any]:
        """Reply with the fixed message; no sources are shown."""
        return {"answer": prompts.DECLINE, "citations": [], "declined": True}

    def finish(state: State) -> dict[str, Any]:
        """Add the reply to the conversation and forget turns beyond the window."""
        reply = AIMessage(state["answer"], id=str(uuid.uuid4()))
        history = [*state["messages"], reply]
        keep = 2 * cfg.memory_window_turns  # one question + one reply per turn
        forget = [RemoveMessage(id=m.id) for m in history[:-keep] if m.id]
        return {"messages": [*forget, reply]}

    graph = StateGraph(State)
    graph.add_node("rewrite", rewrite)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("check_citations", check_citations)
    graph.add_node("decline", decline)
    graph.add_node("smalltalk", smalltalk)
    graph.add_node("finish", finish)
    graph.add_edge(START, "rewrite")
    graph.add_conditional_edges("rewrite", after_rewrite)
    graph.add_edge("smalltalk", "finish")
    graph.add_conditional_edges("retrieve", grade)
    graph.add_edge("generate", "check_citations")
    graph.add_conditional_edges("check_citations", after_check)
    graph.add_edge("decline", "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())


@dataclass(frozen=True)
class Reply:
    """One turn's result, for the UI and the command-line script."""

    answer: str
    citations: list[Citation]
    declined: bool
    standalone_question: str
    kind: str = "question"  # or the small-talk type, which has no sources


def ask(graph: CompiledStateGraph, thread_id: str, question: str) -> Reply:
    """Run one user turn in the given conversation.

    Args:
        graph: From ``build_graph``.
        thread_id: Identifies the conversation; earlier turns are remembered.
        question: The user's message.

    Returns:
        The reply text, its citations and whether it declined.
    """
    state = graph.invoke(turn_input(question), config=turn_config(thread_id))
    return reply_from_state(state)


def turn_config(thread_id: str) -> Any:
    """The run config for one turn: the conversation to continue, and trace labels.

    In LangSmith, each turn is a run named "chat turn"; the ``thread_id``
    metadata groups the turns of one conversation in the Threads view.
    """
    return {
        "configurable": {"thread_id": thread_id},
        "run_name": "chat turn",
        "metadata": {"thread_id": thread_id},
    }


def turn_input(question: str) -> dict[str, Any]:
    """The graph input for one turn: the new message, with per-turn fields cleared."""
    return {**_TURN_RESET, "messages": [HumanMessage(question, id=str(uuid.uuid4()))]}


def reply_from_state(state: dict[str, Any]) -> Reply:
    """Read the finished turn's reply from the graph state."""
    return Reply(
        answer=state["answer"],
        citations=state["citations"],
        declined=state["declined"],
        standalone_question=state["standalone_question"],
        kind=state.get("kind", "question"),
    )


# --- Helpers --------------------------------------------------------------------


def renumber_citations(
    answer: str, cited: Sequence[str], sources: Sequence[Source]
) -> tuple[str, list[Citation]]:
    """Replace [S1]-style labels with [1], [2]... and build the citation list.

    Numbers follow first appearance in the answer. Labels that match no source
    are removed from the text. Sources listed in ``cited`` but never used
    inline are still listed, after the inline ones.

    Args:
        answer: The model's answer text.
        cited: The labels the model reported using.
        sources: The sources it was given.

    Returns:
        The rewritten answer and its citations (empty if none were valid).
    """
    by_label = {s["label"]: s for s in sources}
    numbers: dict[str, int] = {}

    def number(label: str) -> int:
        if label not in numbers:
            numbers[label] = len(numbers) + 1
        return numbers[label]

    def replace(match: re.Match[str]) -> str:
        labels = [part.strip() for part in match.group(1).split(",")]
        valid = [number(label) for label in labels if label in by_label]
        return f"[{', '.join(str(n) for n in dict.fromkeys(valid))}]" if valid else ""

    text = _CITE_GROUP.sub(replace, answer)
    text = re.sub(r"[ \t]+([.,;:])", r"\1", text).strip()  # space left by a removed label
    for label in cited:
        if label.strip() in by_label:
            number(label.strip())
    citations = [
        Citation(
            number=n,
            section_path=by_label[label]["section_path"],
            page_start=by_label[label]["page_start"],
            page_end=by_label[label]["page_end"],
            pages=_pages(by_label[label]["page_start"], by_label[label]["page_end"]),
        )
        for label, n in numbers.items()
    ]
    return text, citations


def _to_source(index: int, doc: Document, reranked: bool) -> Source:
    """Turn a retrieved chunk into a numbered source (S1 is the best)."""
    meta = doc.metadata
    return Source(
        label=f"S{index + 1}",
        chunk_id=str(meta["chunk_id"]),
        text=doc.page_content,
        section_path=str(meta["section_path"]),
        page_start=int(meta["page_start"]),
        page_end=int(meta["page_end"]),
        score=meta.get(RERANK_SCORE) if reranked else meta.get(VECTOR_SCORE),
    )


def _pages(start: int, end: int) -> str:
    """Format a page range: "p. 38" or "pp. 79-80"."""
    return f"p. {start}" if start == end else f"pp. {start}-{end}"


def _last_question(state: State) -> str:
    """The latest user message, used if the rewrite comes back empty."""
    return str(state["messages"][-1].content)
