"""Tests for structure-aware chunking (long sections split by LangChain's splitter).

Tokens are counted as words here, so expected sizes are easy to read; the real
ingestion uses the embedding model's tokenizer.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from ask_iphone.ingestion.chunker import Chunk, ChunkerConfig, chunk_document
from ask_iphone.ingestion.pdf_parser import Block, BlockKind, parse_pdf

SOURCE = "guide.pdf"
CONFIG = ChunkerConfig(max_tokens=60, overlap_tokens=10, intro_merge_max_tokens=8)


def words(text: str) -> int:
    return len(text.split())


def chapter(text: str, page: int = 1) -> Block:
    return Block(BlockKind.CHAPTER, text, page, str(page))


def section(text: str, page: int = 1) -> Block:
    return Block(BlockKind.SECTION, text, page, str(page))


def subsection(text: str, page: int = 1) -> Block:
    return Block(BlockKind.SUBSECTION, text, page, str(page))


def para(text: str, page: int = 1) -> Block:
    return Block(BlockKind.PARAGRAPH, text, page, str(page))


def sentence(label: str, length: int = 8) -> str:
    """A sentence of ``length`` words that is easy to find again."""
    return " ".join([label.capitalize(), *["word"] * (length - 2), "end."])


def chunk(blocks: list[Block], config: ChunkerConfig = CONFIG) -> list[Chunk]:
    return chunk_document(blocks, SOURCE, config, count_tokens=words)


# --- grouping and breadcrumbs ------------------------------------------------


def test_each_heading_path_becomes_a_chunk_with_breadcrumb() -> None:
    chunks = chunk(
        [
            chapter("Basics"),
            para("Chapter intro text."),
            section("Type text"),
            subsection("Enter text"),
            para(sentence("keyboard")),
        ]
    )
    assert [c.section_path for c in chunks] == ["Basics", "Basics > Type text > Enter text"]
    assert chunks[1].text == f"Basics > Type text > Enter text\n\n{sentence('keyboard')}"
    assert chunks[1].body == sentence("keyboard")
    assert (chunks[1].chapter, chunks[1].section, chunks[1].subsection) == (
        "Basics",
        "Type text",
        "Enter text",
    )


def test_heading_without_text_produces_no_chunk() -> None:
    chunks = chunk([chapter("Basics"), section("Empty"), section("Full"), para("Some text.")])
    assert [c.section_path for c in chunks] == ["Basics > Full"]


def test_new_section_clears_previous_subsection() -> None:
    chunks = chunk(
        [
            chapter("Basics"),
            section("A"),
            subsection("A1"),
            para("Text one."),
            section("B"),
            para("Text two."),
        ]
    )
    assert chunks[-1].section_path == "Basics > B"
    assert chunks[-1].subsection == ""


# --- intro merging -------------------------------------------------------------


def test_short_intro_merges_into_first_subsection() -> None:
    chunks = chunk(
        [
            chapter("Basics"),
            section("Type text"),
            para("Short intro."),
            subsection("Enter text"),
            para("Tap a field."),
        ]
    )
    assert len(chunks) == 1
    assert chunks[0].section_path == "Basics > Type text > Enter text"
    assert chunks[0].body == "Short intro.\n\nTap a field."


def test_long_intro_stays_separate() -> None:
    long_intro = sentence("intro", length=12)  # over the 8-token merge limit
    chunks = chunk([chapter("C"), section("S"), para(long_intro), subsection("Sub"), para("Text.")])
    assert [c.section_path for c in chunks] == ["C > S", "C > S > Sub"]


def test_intro_without_following_subsection_stays_separate() -> None:
    chunks = chunk([chapter("C"), section("S"), para("Short intro."), section("T"), para("x.")])
    assert [c.section_path for c in chunks] == ["C > S", "C > T"]


# --- splitting -------------------------------------------------------------------


def test_section_under_limit_is_not_split() -> None:
    chunks = chunk([chapter("C"), para(sentence("a")), para(sentence("b"))])
    assert len(chunks) == 1
    assert chunks[0].chunks_in_section == 1


def test_long_section_splits_into_pieces_under_the_limit() -> None:
    paragraphs = [para(sentence(f"p{i}", length=10)) for i in range(12)]  # 120 words
    chunks = chunk([chapter("C"), *paragraphs])
    assert len(chunks) > 1
    assert all(c.token_count <= CONFIG.max_tokens for c in chunks)  # breadcrumb included
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert {c.chunks_in_section for c in chunks} == {len(chunks)}


def test_splits_fall_between_paragraphs() -> None:
    paragraphs = [sentence(f"p{i}", length=10) for i in range(12)]
    chunks = chunk([chapter("C"), *map(para, paragraphs)])
    for c in chunks:
        for piece in c.body.split("\n\n"):
            assert any(piece in p for p in paragraphs), f"paragraph was cut: {piece!r}"


def test_oversized_paragraph_falls_back_to_sentences() -> None:
    huge = " ".join(sentence(f"s{i}", length=10) for i in range(10))  # 100 words, one paragraph
    chunks = chunk([chapter("C"), para(huge)])
    assert len(chunks) > 1
    assert all(c.token_count <= CONFIG.max_tokens for c in chunks)
    assert all(c.body.rstrip().endswith("end.") for c in chunks)  # cut at sentence ends


# --- overlap ---------------------------------------------------------------------


def test_later_pieces_start_with_end_of_previous_piece() -> None:
    paragraphs = [sentence(f"p{i}", length=5) for i in range(30)]  # short paragraphs
    chunks = chunk([chapter("C"), *map(para, paragraphs)])
    assert len(chunks) > 1
    for previous, current in zip(chunks, chunks[1:], strict=False):
        first_paragraph = current.body.split("\n\n")[0]
        assert first_paragraph in previous.body
        assert words(first_paragraph) <= CONFIG.overlap_tokens


def test_first_piece_and_separate_sections_have_no_overlap() -> None:
    chunks = chunk([chapter("C"), section("A"), para("Alpha text."), section("B"), para("Beta.")])
    assert chunks[1].body == "Beta."


# --- pages and ids ---------------------------------------------------------------


def test_chunk_crossing_a_page_break_records_the_range() -> None:
    chunks = chunk([chapter("C", page=4), para("Starts here.", page=4), para("Ends.", page=5)])
    assert (chunks[0].page_start, chunks[0].page_end) == (4, 5)
    assert (chunks[0].page_label_start, chunks[0].page_label_end) == ("4", "5")


def test_split_pieces_get_the_pages_of_their_own_paragraphs() -> None:
    texts = [sentence(f"p{i}", length=10) for i in range(12)]
    page_of = {text: 4 if i < 6 else 5 for i, text in enumerate(texts)}
    chunks = chunk([chapter("C", page=4), *(para(t, page=page_of[t]) for t in texts)])
    assert len(chunks) > 1
    for c in chunks:
        pages = [page_of[p] for p in c.body.split("\n\n")]
        assert (c.page_start, c.page_end) == (min(pages), max(pages)), c.body
    assert chunks[0].page_start == 4
    assert chunks[-1].page_end == 5


def test_piece_that_repeats_text_from_an_earlier_page_starts_on_that_page() -> None:
    texts = [sentence(f"p{i}", length=5) for i in range(30)]  # short: overlap repeats them
    page_of = {text: 1 + i // 10 for i, text in enumerate(texts)}
    chunks = chunk([chapter("C"), *(para(t, page=page_of[t]) for t in texts)])
    for c in chunks[1:]:
        first_paragraph = c.body.split("\n\n")[0]
        assert c.page_start == page_of[first_paragraph]


def test_piece_not_found_in_its_section_is_an_error() -> None:
    from ask_iphone.ingestion.chunker import _locate

    assert _locate("one two three two", ["one two", "two three", "two"]) == [0, 4, 14]
    with pytest.raises(ValueError, match="not found"):
        _locate("one two", ["three"])


def test_ids_are_unique_and_stable_uuids() -> None:
    blocks = [chapter("C"), section("Settings"), para("One."), section("Settings"), para("Two.")]
    first, second = chunk(blocks), chunk(blocks)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len({c.chunk_id for c in first}) == len(first)  # same heading twice, different ids
    assert all(str(uuid.UUID(c.chunk_id)) == c.chunk_id for c in first)  # Qdrant point IDs


def test_metadata_has_no_null_values() -> None:
    metadata = chunk([chapter("C"), para("Text.")])[0].metadata()
    assert metadata["subsection"] == ""
    assert all(value is not None for value in metadata.values())


def test_to_document_carries_id_text_and_citation_metadata() -> None:
    c = chunk([chapter("C", page=3), para("Text.", page=3)])[0]
    document = c.to_document(embedding_model="m")
    assert document.id == c.chunk_id
    assert document.page_content == c.text
    assert document.metadata["page_start"] == 3
    assert document.metadata["embedding_model"] == "m"
    assert document.metadata["chunk_id"] == c.chunk_id  # search results come back without .id
    assert "text" not in document.metadata  # the vector store keeps page_content separately


def test_overlap_must_be_less_than_half_the_limit() -> None:
    with pytest.raises(ValueError):
        ChunkerConfig(max_tokens=100, overlap_tokens=50)


# --- real guide ------------------------------------------------------------------

REAL_GUIDE = Path(__file__).resolve().parents[1] / "data" / "iphone_user_guide_ios7.1.pdf"


@pytest.mark.skipif(not REAL_GUIDE.is_file(), reason="source PDF is not in the repository")
def test_real_guide_chunks() -> None:
    parsed = parse_pdf(REAL_GUIDE)
    chunks = chunk_document(parsed.blocks, parsed.source)  # real tokenizer and defaults
    sizes = sorted(c.token_count for c in chunks)
    assert 250 <= len(chunks) <= 320
    assert sizes[-1] <= ChunkerConfig().max_tokens
    assert 150 <= sizes[len(sizes) // 2] <= 200  # median
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    enter_text = next(c for c in chunks if c.section_path == "Basics > Type text > Enter text")
    assert enter_text.body.startswith("The onscreen keyboard lets you enter text")  # merged intro
    assert enter_text.page_start == 25
