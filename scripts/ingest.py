"""Fill the Qdrant collection with the iPhone User Guide.

Run once, offline, before building the chatbot image; the chatbot never runs
this and never ingests at startup.

    python scripts/ingest.py             # parse, chunk, embed, upload, verify
    python scripts/ingest.py --dry-run   # parse and chunk only: no keys, no API calls

A full run recreates the collection first, so re-running it (for example after
changing the chunk size) leaves exactly the new chunks in the collection.

Exit codes: 0 success, 1 ingestion failed, 2 missing or invalid settings.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run from a checkout without installing the package

from ask_iphone.config import ConfigError, Settings, get_settings  # noqa: E402
from ask_iphone.ingestion.chunker import ChunkerConfig  # noqa: E402
from ask_iphone.ingestion.indexer import IngestionError, IngestReport, run_ingestion  # noqa: E402

DEFAULT_PDF = ROOT / "data" / "iphone_user_guide_ios7.1.pdf"
SAMPLE_QUESTIONS = (
    "How do I take a screenshot?",
    "How do I turn on AssistiveTouch?",
    "How do I install apps on an Android phone?",  # not in the guide: expect weak scores
)
SAMPLE_TOP_K = 3

logger = logging.getLogger("ingest")


def main(argv: list[str] | None = None) -> int:
    """Run the ingestion from the command line and return the exit code.

    Loads the settings (optional for a dry run), checks the PDF exists, runs
    the ingestion, prints the report and, after a full run, a few sample
    searches that show the collection answers questions.

    Args:
        argv: Command-line arguments; ``None`` reads them from ``sys.argv``.

    Returns:
        0 on success, 1 if the PDF is missing or ingestion failed, 2 if the
        settings are missing or invalid.
    """
    args = _parse_args(argv)
    settings = _load_settings(dry_run=args.dry_run)
    if settings is None and not args.dry_run:
        return 2
    logging.basicConfig(
        level=settings.log_level if settings else "INFO",
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpx2"):  # they log every request URL
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if not args.pdf.is_file():
        logger.error("PDF not found: %s", args.pdf)
        return 1

    try:
        report = run_ingestion(
            args.pdf,
            _chunker_config(settings),
            settings=settings,
            dry_run=args.dry_run,
        )
    except IngestionError as exc:
        logger.error("Ingestion failed: %s", exc)
        return 1
    except Exception as exc:  # OpenAI or Qdrant refused (no credits, bad key, timeout...)
        logger.error("Ingestion failed: %s: %s", type(exc).__name__, exc)
        return 1

    _print_report(report)
    if not args.dry_run and settings is not None:
        _print_sample_searches(settings)
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command-line options.

    Options:
        --pdf: The PDF to ingest; defaults to the guide in ``data/``.
        --dry-run: Parse and chunk only, with no keys and no API calls.
    """
    parser = argparse.ArgumentParser(description="Fill the Qdrant collection with the user guide.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="PDF to ingest")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="parse and chunk only; no API keys needed and nothing is uploaded",
    )
    return parser.parse_args(argv)


def _load_settings(*, dry_run: bool) -> Settings | None:
    """Load and validate the settings from the environment or ``.env``.

    A full run cannot continue without them, so the error is printed and
    ``None`` returned (``main`` then exits with code 2). A dry run makes no
    API calls, so it continues with the default chunk sizes and a note.
    The message names missing variables, never their values.

    Args:
        dry_run: Whether this is a dry run.

    Returns:
        The settings, or ``None`` if they could not be loaded.
    """
    try:
        return get_settings()
    except ConfigError as exc:
        if dry_run:
            print(f"Note: settings not loaded ({exc}); using default chunk sizes.")
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return None


def _chunker_config(settings: Settings | None) -> ChunkerConfig:
    """Build the chunk size limits from the settings.

    Lets ``CHUNK_MAX_TOKENS`` and the other chunk settings be changed without
    editing code, for the 400/600/800 comparison in step 11. Without
    settings (a dry run with no ``.env``), the chunker's defaults are used.
    """
    if settings is None:
        return ChunkerConfig()
    return ChunkerConfig(
        max_tokens=settings.chunk_max_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
        intro_merge_max_tokens=settings.intro_merge_max_tokens,
    )


def _print_report(report: IngestReport) -> None:
    """Print the ingestion report under a heading."""
    print("\n=== Ingestion report ===")
    for line in report.lines():
        print(line)


def _print_sample_searches(settings: Settings) -> None:
    """Show that the collection answers questions: top matches for a few samples.

    For each sample question, prints the top 3 chunks with their cosine
    similarity score, section path and pages. The last question is not
    covered by the guide, so its scores show what "no good match" looks like,
    a first hint for the decline threshold tuned later.

    Args:
        settings: Supplies the Qdrant cluster, collection and embedding model.
    """
    from ask_iphone.vectorstore import open_vector_store

    store = open_vector_store(settings)
    print("\n=== Sample searches (cosine similarity) ===")
    for question in SAMPLE_QUESTIONS:
        print(f"\nQ: {question}")
        for document, score in store.similarity_search_with_score(question, k=SAMPLE_TOP_K):
            meta = document.metadata
            pages = f"p. {meta['page_start']}"
            if meta["page_end"] != meta["page_start"]:
                pages = f"pp. {meta['page_start']}-{meta['page_end']}"
            print(f"  {score:.3f}  {meta['section_path']}  ({pages})")


if __name__ == "__main__":
    sys.exit(main())
