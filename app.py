"""Chainlit UI for the iPhone User Guide chatbot.

    chainlit run app.py --host 0.0.0.0 --port 8000

The chatbot is built once when the server starts, so the first question is
not slow. Each browser chat gets its own conversation (a LangGraph thread),
so follow-ups work and chats never see each other's history.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

import chainlit as cl

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run without installing

from ask_iphone.chat import (  # noqa: E402
    StepDone,
    build_chatbot,
    check_question,
    format_reply,
    friendly_error,
    stream_turn,
)
from ask_iphone.config import ConfigError, Settings, get_settings  # noqa: E402
from ask_iphone.graph import Reply  # noqa: E402

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

logger = logging.getLogger("ask_iphone.app")

STARTERS = [
    ("Set up Touch ID", "How do I set up Touch ID?"),
    ("Take a screenshot", "How do I take a screenshot?"),
    ("Clean the iPhone", "How should I clean my iPhone?"),
]
PROGRESS_STEP = "iPhone User Guide"  # the parent step that holds each turn's steps


class _App:
    """What the server builds once at startup and every chat shares."""

    settings: Settings | None = None
    graph: CompiledStateGraph | None = None
    startup_error: str | None = None


@cl.on_app_startup
async def startup() -> None:
    """Load the settings and build the chatbot; keep a safe message if that fails."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2"):  # they log every request URL
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        settings = get_settings()
        logging.getLogger("ask_iphone").setLevel(settings.log_level)
        settings.export_tracing_env()
        _App.graph = await asyncio.to_thread(build_chatbot, settings)
        _App.settings = settings
        logger.info("Chatbot ready")
    except ConfigError as exc:  # names the missing variables, never their values
        _App.startup_error = f"The chatbot is not configured: {exc}"
        logger.error(_App.startup_error)
    except Exception as exc:
        logger.exception("Startup failed")
        _App.startup_error = friendly_error(exc)


@cl.set_starters
async def starters(user: cl.User | None = None, language: str | None = None) -> list[cl.Starter]:
    """Example questions shown on the empty chat screen."""
    return [cl.Starter(label=label, message=message) for label, message in STARTERS]


@cl.on_chat_start
async def start_chat() -> None:
    """Give this chat its own conversation thread."""
    cl.user_session.set("thread_id", str(uuid.uuid4()))


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Answer one message, showing the graph's steps while it works."""
    if _App.graph is None or _App.settings is None:
        await cl.Message(_App.startup_error or "The chatbot is still starting.").send()
        return
    problem = check_question(message.content, _App.settings.max_question_chars)
    if problem:
        await cl.Message(problem).send()
        return

    thread_id = cl.user_session.get("thread_id")
    reply: Reply | None = None
    try:
        # Chainlit shows "Using <name>" while running and "Used <name>" after.
        async with cl.Step(name=PROGRESS_STEP, type="run", show_input=False):
            async for event in stream_turn(_App.graph, thread_id, message.content):
                if isinstance(event, StepDone):
                    async with cl.Step(name=event.label, type="tool", show_input=False) as step:
                        step.output = event.detail
                else:
                    reply = event
    except Exception as exc:
        logger.exception("Turn failed")
        await cl.Message(friendly_error(exc)).send()
        return
    if reply is not None:
        await cl.Message(format_reply(reply)).send()
