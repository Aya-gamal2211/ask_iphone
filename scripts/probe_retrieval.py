"""Measure retrieval on the live collection: scores, timings and key access.

Run after ingestion, with the keys in ``.env``:

    python scripts/probe_retrieval.py

It asks questions the guide answers and questions it does not, and prints
the top chunks with their rerank and vector scores. The gap between the two
groups is what the graph's decline threshold (step 6) is chosen from.

Run it once more with a read-only Qdrant key in ``QDRANT_API_KEY`` to check
that the key reviewers get can search. To compare rerankers, run it again
with another model, e.g. ``RERANK_MODEL=ms-marco-MiniLM-L-12-v2``.

Exit codes: 0 done, 2 missing or invalid settings.
"""

from __future__ import annotations

import logging
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run from a checkout without installing the package

from ask_iphone.config import ConfigError, get_settings  # noqa: E402
from ask_iphone.retrieval import RERANK_SCORE, VECTOR_SCORE, RetrievalResult, Retriever  # noqa: E402

IN_GUIDE = (
    "How do I take a screenshot?",
    "How do I turn on AssistiveTouch?",
    "How can I turn off the camera shutter sound?",
    "How do I set up Touch ID?",
    "How do I use Siri to set an alarm?",
    "How do I delete an app?",
    "What does the Do Not Disturb icon look like in the status bar?",
    "How do I share photos with AirDrop?",
    "How do I block a phone number?",
    "How should I clean my iPhone?",
)
NOT_IN_GUIDE = (
    "How do I install apps on an Android phone?",
    "What is new in iOS 17?",
    "How much does an iPhone 5s cost?",
    "What is the capital of France?",
    "How do I bake sourdough bread?",
)


def main() -> int:
    """Run every probe question and print the scores and a summary.

    Returns:
        0 when done, 2 if the settings cannot be loaded.
    """
    try:
        settings = get_settings()
    except ConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    logging.basicConfig(level="WARNING", format="%(levelname)s %(name)s: %(message)s")

    retriever = Retriever.from_settings(settings)
    best: dict[str, list[float]] = {"in guide": [], "not in guide": []}
    for group, questions in (("in guide", IN_GUIDE), ("not in guide", NOT_IN_GUIDE)):
        print(f"\n=== {group.upper()} ===")
        for question in questions:
            result = retriever.retrieve(question)
            _print_result(question, result)
            if result.top:
                best[group].append(_top_score(result))
    _print_summary(best)
    return 0


def _top_score(result: RetrievalResult) -> float:
    """The best chunk's rerank score, or its vector score if reranking was not used."""
    meta = result.top[0].metadata
    return meta[RERANK_SCORE] if result.reranked else meta[VECTOR_SCORE]


def _print_result(question: str, result: RetrievalResult) -> None:
    """Print one question's top chunks with scores, pages and timings."""
    timing = ", ".join(f"{stage} {secs:.2f}s" for stage, secs in result.seconds.items())
    print(f"\nQ: {question}")
    print(f"   {len(result.candidates)} candidates, reranked: {'yes' if result.reranked else 'no'}")
    print(f"   time: {timing}")
    for doc in result.top:
        meta = doc.metadata
        rerank = meta[RERANK_SCORE]
        rerank_text = f"{rerank:.3f}" if rerank is not None else "  -  "
        pages = f"p. {meta['page_start']}"
        if meta["page_end"] != meta["page_start"]:
            pages = f"pp. {meta['page_start']}-{meta['page_end']}"
        print(
            f"   rerank {rerank_text}  vector {meta[VECTOR_SCORE]:.3f}  "
            f"{meta['section_path']}  ({pages})"
        )


def _print_summary(best: dict[str, list[float]]) -> None:
    """Print the best-chunk score range of each group, the input for the threshold."""
    print("\n=== Best-chunk score per group ===")
    for group, scores in best.items():
        if scores:
            print(
                f"{group:>13}: min {min(scores):.3f}  median {statistics.median(scores):.3f}"
                f"  max {max(scores):.3f}"
            )
    if best["in guide"] and best["not in guide"]:
        gap = min(best["in guide"]) - max(best["not in guide"])
        verdict = "clean separation" if gap > 0 else "groups overlap"
        print(f"          gap: {gap:+.3f} ({verdict})")


if __name__ == "__main__":
    sys.exit(main())
