"""What the UI needs from the chatbot, kept free of Chainlit so it can be tested.

``app.py`` (Chainlit) and ``scripts/ask.py`` (terminal) both build the
chatbot with ``build_chatbot``. The UI streams a turn with ``stream_turn``,
which reports each finished graph step and then the reply. The helpers below
turn a reply into Markdown, check the user's input and map failures to
messages that are safe to show: no keys, URLs or stack traces.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ask_iphone.graph import (
    Citation,
    GraphConfig,
    Reply,
    build_graph,
    make_chat_model,
    reply_from_state,
    turn_config,
    turn_input,
)

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from ask_iphone.config import Settings

logger = logging.getLogger(__name__)

# What the user sees while each graph step runs, and after it finishes.
STEP_LABELS: dict[str, str] = {
    "rewrite": "Understanding your question",
    "retrieve": "Searching the guide",
    "generate": "Writing the answer",
    "check_citations": "Checking the citations",
}
QUIET_STEPS = frozenset({"smalltalk", "decline", "finish"})  # not shown as steps

EMPTY_QUESTION = "Please type a question about your iPhone."
TOO_LONG = (
    "That message is {length:,} characters long; the limit is {limit:,}. "
    "Please ask a shorter question."
)


def build_chatbot(settings: Settings) -> CompiledStateGraph:
    """Build the graph with its models and retriever, and warm the retriever up.

    The warm-up runs one search so the first real question does not pay for
    connecting to Qdrant and loading the reranker.
    """
    from ask_iphone.retrieval import Retriever

    retriever = Retriever.from_settings(settings)
    retriever.retrieve("How do I set up Touch ID?")
    return build_graph(
        make_chat_model(settings, max_tokens=settings.answer_max_tokens),
        retriever,
        GraphConfig.from_settings(settings),
        rewrite_llm=make_chat_model(settings, settings.rewrite_model),
    )


def check_question(text: str, max_chars: int) -> str | None:
    """Return a message to show instead of answering, or None if the input is fine."""
    if not text.strip():
        return EMPTY_QUESTION
    if len(text) > max_chars:
        return TOO_LONG.format(length=len(text), limit=max_chars)
    return None


@dataclass(frozen=True)
class StepDone:
    """A graph step finished; ``detail`` says what it found, for the UI."""

    node: str
    label: str
    detail: str


async def stream_turn(
    graph: CompiledStateGraph, thread_id: str, question: str
) -> AsyncIterator[StepDone | Reply]:
    """Run one turn, yielding each shown step as it finishes, then the ``Reply``."""
    config = turn_config(thread_id)
    async for update in graph.astream(turn_input(question), config, stream_mode="updates"):
        for node, values in update.items():
            if node in STEP_LABELS:
                yield StepDone(node, STEP_LABELS[node], step_detail(node, values or {}))
    state = await graph.aget_state(config)
    yield reply_from_state(state.values)


def step_detail(node: str, values: dict[str, Any]) -> str:
    """Summarize what a step produced, in one or two lines."""
    if node == "rewrite":
        if values.get("kind", "question") != "question":
            return "Small talk, no search needed."
        queries = "; ".join(values.get("search_queries") or [])
        detail = f"Searching for: {values.get('standalone_question', '')}"
        return f"{detail}\nAlso as: {queries}" if queries else detail
    if node == "retrieve":
        sources = values.get("sources") or []
        if not sources:
            return "No passages found."
        lines = [f"{s['label']} {s['section_path']} ({_score(s['score'])})" for s in sources]
        return "Best passages:\n" + "\n".join(lines)
    if node == "check_citations":
        return "No supported answer." if values.get("declined") else "Citations checked."
    return ""


def _score(score: float | None) -> str:
    return "unscored" if score is None else f"score {score:.2f}"


def format_reply(reply: Reply) -> str:
    """The reply as Markdown: the answer, then its sources with section and pages."""
    if not reply.citations:
        return reply.answer
    return f"{reply.answer}\n\n{format_sources(reply.citations)}"


def format_sources(citations: list[Citation]) -> str:
    """A numbered Markdown list: ``[1] Basics › Security › Touch ID — p. 38``."""
    lines = [
        f"- **[{c['number']}]** {c['section_path'].replace(' > ', ' › ')} — {c['pages']}"
        for c in citations
    ]
    return "**Sources** (iPhone User Guide for iOS 7.1)\n" + "\n".join(lines)


def friendly_error(exc: BaseException) -> str:
    """A message for the user when a turn fails; the details go to the log only."""
    import openai
    from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

    if isinstance(exc, openai.AuthenticationError | openai.PermissionDeniedError):
        return "The OpenAI API key was rejected. Check OPENAI_API_KEY in the .env file."
    if isinstance(exc, UnexpectedResponse) and exc.status_code in (401, 403):
        return "The Qdrant API key was rejected. Check QDRANT_API_KEY in the .env file."
    if isinstance(exc, openai.RateLimitError):
        return "The language model is busy right now. Please try again in a moment."
    if isinstance(exc, openai.APITimeoutError | openai.APIConnectionError):
        return "The language model could not be reached in time. Please try again."
    if isinstance(exc, ResponseHandlingException | UnexpectedResponse | TimeoutError):
        return "The guide's search index could not be reached. Please try again."
    return "Something went wrong while answering. Please try again."
