"""Tests for the UI helpers: input checks, reply formatting, errors and streaming."""

from __future__ import annotations

import asyncio

import httpx
import openai
import pytest
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from ask_iphone import prompts
from ask_iphone.chat import (
    EMPTY_QUESTION,
    StepDone,
    check_question,
    format_reply,
    friendly_error,
    step_detail,
    stream_turn,
)
from ask_iphone.graph import Reply
from test_graph import GOOD, FakeLLM, FakeRetriever, answer, graph, rewrite

CITES = [
    {
        "number": 1,
        "section_path": "Basics > Security > Touch ID sensor",
        "page_start": 38,
        "page_end": 38,
        "pages": "p. 38",
    },
    {
        "number": 2,
        "section_path": "Camera > Screenshots",
        "page_start": 79,
        "page_end": 80,
        "pages": "pp. 79-80",
    },
]


def reply(answer_text: str, citations: list, **kw: object) -> Reply:
    return Reply(answer_text, citations, declined=False, standalone_question="q", **kw)  # type: ignore[arg-type]


# --- Input ----------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_input_is_refused(text: str) -> None:
    assert check_question(text, 100) == EMPTY_QUESTION


def test_long_input_is_refused_with_the_limit() -> None:
    message = check_question("x" * 2001, 2000)
    assert message is not None and "2,001" in message and "2,000" in message


def test_normal_input_passes() -> None:
    assert check_question("How do I set up Touch ID?", 2000) is None


# --- Formatting -----------------------------------------------------------------


def test_reply_lists_sources_with_section_and_pages() -> None:
    text = format_reply(reply("Open Settings [1], then Camera [2].", CITES))
    assert text.startswith("Open Settings [1], then Camera [2].")
    assert "**[1]** Basics › Security › Touch ID sensor — p. 38" in text
    assert "**[2]** Camera › Screenshots — pp. 79-80" in text


def test_reply_without_citations_has_no_sources_block() -> None:
    text = format_reply(reply(prompts.SMALLTALK["thanks"], [], kind="thanks"))
    assert text == prompts.SMALLTALK["thanks"]


def test_step_details_summarize_each_step() -> None:
    rewritten = step_detail(
        "rewrite", {"standalone_question": "Set up Touch ID?", "search_queries": ["a", "b"]}
    )
    assert "Set up Touch ID?" in rewritten and "a; b" in rewritten
    assert "Small talk" in step_detail("rewrite", {"kind": "greeting"})
    found = step_detail(
        "retrieve", {"sources": [{"label": "S1", "section_path": "Camera", "score": 0.91}]}
    )
    assert "S1 Camera (score 0.91)" in found
    assert step_detail("retrieve", {"sources": []}) == "No passages found."


# --- Errors ---------------------------------------------------------------------


def _response(status: int) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("POST", "https://api.example"))


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (openai.AuthenticationError("bad", response=_response(401), body=None), "OPENAI_API_KEY"),
        (openai.RateLimitError("slow", response=_response(429), body=None), "busy"),
        (openai.APITimeoutError(request=httpx.Request("POST", "https://x")), "in time"),
        (UnexpectedResponse(403, "Forbidden", b"", httpx.Headers()), "QDRANT_API_KEY"),
        (ResponseHandlingException(TimeoutError()), "search index"),
        (ValueError("boom"), "Something went wrong"),
    ],
)
def test_errors_map_to_safe_messages(exc: BaseException, expected: str) -> None:
    message = friendly_error(exc)
    assert expected in message
    assert "https://" not in message and "boom" not in message


# --- Streaming ------------------------------------------------------------------


def test_stream_reports_steps_in_order_then_the_reply() -> None:
    llm = FakeLLM([rewrite()], [answer("Open Settings [S1].", ["S1"])])
    g = graph(llm, FakeRetriever(GOOD))

    async def collect() -> list:
        return [event async for event in stream_turn(g, "t", "How do I set up Touch ID?")]

    events = asyncio.run(collect())
    steps = [e.node for e in events if isinstance(e, StepDone)]
    assert steps == ["rewrite", "retrieve", "generate", "check_citations"]
    final = events[-1]
    assert isinstance(final, Reply) and final.answer == "Open Settings [1]."


def test_stream_of_small_talk_shows_only_the_rewrite_step() -> None:
    llm = FakeLLM([rewrite("hi", kind="greeting")], [])
    g = graph(llm, FakeRetriever(GOOD))

    async def collect() -> list:
        return [event async for event in stream_turn(g, "t", "hi")]

    events = asyncio.run(collect())
    assert [e.node for e in events if isinstance(e, StepDone)] == ["rewrite"]
    assert events[-1].answer == prompts.SMALLTALK["greeting"]
