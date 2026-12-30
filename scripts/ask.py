"""Ask the chatbot from the terminal: the same graph as the UI, with timings.

    python scripts/ask.py                                  # interactive; empty line quits
    python scripts/ask.py "How do I set up Touch ID?" "Can it buy apps?"

All questions of one run share a conversation, so follow-ups work. Each reply
shows its citations and how long the turn took (the limit is 15 s).

Exit codes: 0 done, 2 missing or invalid settings.
"""

from __future__ import annotations

import logging
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run from a checkout without installing the package

from ask_iphone.config import ConfigError, get_settings  # noqa: E402
from ask_iphone.graph import GraphConfig, Reply, ask, build_graph, make_chat_model  # noqa: E402
from ask_iphone.retrieval import Retriever  # noqa: E402


def main(argv: list[str]) -> int:
    """Build the chatbot, then answer the given questions or read them from stdin.

    Args:
        argv: Questions to ask in order; none means interactive.

    Returns:
        0 when done, 2 if the settings are missing or invalid.
    """
    try:
        settings = get_settings()
    except ConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    logging.basicConfig(level=settings.log_level, format="%(levelname)-7s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2"):  # they log every request URL
        logging.getLogger(noisy).setLevel(logging.WARNING)
    settings.export_tracing_env()

    start = time.perf_counter()
    graph = build_graph(
        make_chat_model(settings),
        Retriever.from_settings(settings),
        GraphConfig.from_settings(settings),
        rewrite_llm=make_chat_model(settings, settings.rewrite_model),
    )
    print(f"Ready in {time.perf_counter() - start:.1f}s\n")

    thread_id = str(uuid.uuid4())
    questions = iter(argv) if argv else _read_questions()
    for question in questions:
        start = time.perf_counter()
        reply = ask(graph, thread_id, question)
        _print_reply(question, reply, time.perf_counter() - start)
    return 0


def _read_questions():  # noqa: ANN202  (a simple generator)
    """Yield questions typed by the user until an empty line or end of input."""
    while True:
        try:
            question = input("You: ").strip()
        except EOFError:
            return
        if not question:
            return
        yield question


def _print_reply(question: str, reply: Reply, seconds: float) -> None:
    """Print one turn: the question, the rewritten question, the answer and sources."""
    print(f"Q: {question}")
    if reply.standalone_question and reply.standalone_question != question:
        print(f"   (searched as: {reply.standalone_question})")
    print(f"A: {reply.answer}")
    for citation in reply.citations:
        print(f"   [{citation['number']}] {citation['section_path']}, {citation['pages']}")
    status = "declined" if reply.declined else "answered"
    print(f"   -- {status} in {seconds:.1f}s\n")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
