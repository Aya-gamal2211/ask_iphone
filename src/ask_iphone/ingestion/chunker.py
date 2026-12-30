"""Turn parsed blocks into retrieval chunks.

Strategy: structure-aware chunking, chosen from the measured shape of the guide
(section median about 170 tokens, 90th percentile about 420, maximum about 1,800).

1. **Split at the finest heading.** The author already marked topic boundaries
   with chapter, section and subsection headings, so they are used directly.
2. **Merge short intros.** A one-line section intro ("The onscreen keyboard lets
   you enter text when needed.") is moved into the section's first subsection
   instead of becoming a near-empty chunk.
3. **Split only long sections, with LangChain's RecursiveCharacterTextSplitter.**
   About 95% of sections fit in one chunk and are not split. A longer one is
   cut between paragraphs first, then between lines, sentences and words,
   with the sizes measured in tokens.
4. **Overlap only inside a split section.** The splitter repeats up to
   ``overlap_tokens`` of the previous piece at the start of the next one.
   Separate sections get no overlap: the heading already separates the topics.
5. **Prepend the breadcrumb** ("Basics > Type text > Enter text") to the text
   that is embedded, so short chunks still say what they are about. The
   breadcrumb counts toward the size limit.
6. **Record each piece's pages.** The splitter returns plain strings, so each
   piece is found again in the section text and its first and last characters
   are mapped to the pages of the paragraphs they fall in.

Every chunk records its page range and heading path, which the chatbot prints as
the citation.
"""

from __future__ import annotations

import bisect
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import lru_cache

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ask_iphone.ingestion.pdf_parser import Block, BlockKind

TokenCounter = Callable[[str], int]

EMBEDDING_ENCODING = "cl100k_base"  # tokenizer used by OpenAI text-embedding-3 models
BREADCRUMB_SEPARATOR = " > "
PARAGRAPH_SEPARATOR = "\n\n"
# Fixed namespace for chunk IDs: uuid5 of the same key always gives the same UUID.
CHUNK_ID_NAMESPACE = uuid.UUID("5f0c2a8e-7d3b-4c61-9a4e-1b2d3c4e5f60")
# Tried in order: paragraph, line, sentence, word, character.
SPLIT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


@dataclass(frozen=True)
class ChunkerConfig:
    """Size limits, in tokens of the embedding model's tokenizer."""

    max_tokens: int = 600
    overlap_tokens: int = 80
    intro_merge_max_tokens: int = 60

    def __post_init__(self) -> None:
        """Reject limits that cannot produce valid chunks."""
        if self.overlap_tokens >= self.max_tokens // 2:
            raise ValueError("overlap_tokens must be less than half of max_tokens")


@dataclass(frozen=True)
class Chunk:
    """One unit of retrieval, with everything needed to cite it."""

    chunk_id: str
    source: str
    text: str  # breadcrumb + body: what is embedded and what the model reads
    body: str  # the passage alone, for display
    chapter: str
    section: str
    subsection: str
    section_path: str
    page_start: int
    page_end: int
    page_label_start: str
    page_label_end: str
    chunk_index: int  # 0-based position within its section
    chunks_in_section: int
    token_count: int

    def metadata(self) -> dict[str, str | int]:
        """Fields stored next to the vector.

        Missing headings are empty strings rather than nulls, so every record
        has the same fields and filters never meet a null.
        """
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "text": self.text,
            "body": self.body,
            "chapter": self.chapter,
            "section": self.section,
            "subsection": self.subsection,
            "section_path": self.section_path,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "page_label_start": self.page_label_start,
            "page_label_end": self.page_label_end,
            "chunk_index": self.chunk_index,
            "chunks_in_section": self.chunks_in_section,
            "token_count": self.token_count,
        }

    def to_document(self, **extra_metadata: str) -> Document:
        """Return the chunk as a LangChain ``Document``.

        ``page_content`` is ``text`` (breadcrumb + passage), the string that is
        embedded; the ID is the chunk's stable ID; the metadata is the citation
        data plus ``extra_metadata`` (for example the embedding model's name).
        The vector store keeps ``page_content`` in its own field, so ``text`` is
        not repeated in the metadata. ``chunk_id`` is kept there, because Qdrant
        returns search results without ``Document.id``.

        Args:
            **extra_metadata: Fields added to the metadata.

        Returns:
            A document ready for ``QdrantVectorStore.add_documents``.
        """
        metadata = {k: v for k, v in self.metadata().items() if k != "text"}
        return Document(
            id=self.chunk_id,
            page_content=self.text,
            metadata={**metadata, **extra_metadata},
        )


@dataclass
class _Section:
    """Paragraphs under one heading path."""

    ordinal: int  # position in the document; keeps chunk IDs unique for repeated headings
    chapter: str
    section: str = ""
    subsection: str = ""
    paragraphs: list[Block] = field(default_factory=list)

    @property
    def path(self) -> str:
        """The breadcrumb, e.g. "Basics > Type text > Enter text".

        Empty levels are skipped, so a section with no subsection gives
        "Basics > Type text".
        """
        return BREADCRUMB_SEPARATOR.join(
            p for p in (self.chapter, self.section, self.subsection) if p
        )


@dataclass(frozen=True)
class _SectionText:
    """A section's paragraphs joined into one string, with a page map.

    ``starts[i]`` is the character position where paragraph ``i`` begins in
    ``text``; ``pages[i]`` and ``labels[i]`` are that paragraph's page.
    """

    text: str
    starts: list[int]
    pages: list[int]
    labels: list[str]

    def page_at(self, position: int) -> tuple[int, str]:
        """Return the page (number and printed label) of a character position."""
        paragraph = bisect.bisect_right(self.starts, position) - 1
        return self.pages[paragraph], self.labels[paragraph]


def tiktoken_counter(encoding: str = EMBEDDING_ENCODING) -> TokenCounter:
    """Return a function that counts tokens exactly as the embedding model does.

    Sizes are measured in tokens, not characters, because the 600-token limit
    is about what the embedding model and the LLM actually see.

    Args:
        encoding: tiktoken encoding name; ``cl100k_base`` matches
            ``text-embedding-3-small``.

    Returns:
        A function taking a string and returning its token count. The
        tokenizer is downloaded on first use and cached by tiktoken.
    """
    return _cached_counter(encoding)


@lru_cache(maxsize=4)
def _cached_counter(encoding: str) -> TokenCounter:
    """Build the token counter once per encoding and reuse it.

    Loading a tokenizer takes a moment, and the chunker counts tokens thousands
    of times, so the loaded tokenizer is kept in memory.
    """
    import tiktoken  # imported lazily: only ingestion needs it

    tokenizer = tiktoken.get_encoding(encoding)
    return lambda text: len(tokenizer.encode(text))


def chunk_document(
    blocks: Iterable[Block],
    source: str,
    config: ChunkerConfig | None = None,
    count_tokens: TokenCounter | None = None,
) -> list[Chunk]:
    """Chunk a parsed document: the module's entry point.

    Runs the steps in order: group paragraphs under their headings, merge
    short intros, then turn each section into chunks (long sections split
    with ``RecursiveCharacterTextSplitter``, pages mapped per piece,
    breadcrumb prepended).

    Args:
        blocks: The parser's blocks, in reading order.
        source: File name stored with every chunk.
        config: Size limits; defaults to 600 / 80 / 60 tokens.
        count_tokens: Token counter; defaults to the embedding model's tokenizer.

    Returns:
        Chunks in document order.
    """
    config = config or ChunkerConfig()
    count_tokens = count_tokens or tiktoken_counter()
    sections = _merge_short_intros(_group_sections(blocks), config, count_tokens)
    chunks: list[Chunk] = []
    for section in sections:
        chunks.extend(_chunk_section(section, source, config, count_tokens))
    return chunks


# --- 1. Group paragraphs under their heading path --------------------------


def _group_sections(blocks: Iterable[Block]) -> list[_Section]:
    """Group paragraphs under the heading path they belong to.

    Walks the blocks in reading order. Every heading starts a new group, and
    every paragraph joins the current group. A chapter heading clears the
    section and subsection; a section heading clears the subsection, so a
    subsection never carries over into the next section. A heading with no
    paragraphs under it produces no group.

    Args:
        blocks: The parser's blocks, in reading order.

    Returns:
        One ``_Section`` per heading that has text, in document order.
    """
    sections: list[_Section] = []
    current = _Section(ordinal=0, chapter="")
    for block in blocks:
        if block.kind == BlockKind.PARAGRAPH:
            current.paragraphs.append(block)
            continue
        if current.paragraphs:
            sections.append(current)
        if block.kind == BlockKind.CHAPTER:
            current = _Section(len(sections) + 1, chapter=block.text)
        elif block.kind == BlockKind.SECTION:
            current = _Section(len(sections) + 1, current.chapter, section=block.text)
        else:
            current = _Section(
                len(sections) + 1, current.chapter, current.section, subsection=block.text
            )
    if current.paragraphs:
        sections.append(current)
    return sections


# --- 2. Merge short section intros into the first subsection ---------------


def _merge_short_intros(
    sections: list[_Section], config: ChunkerConfig, count_tokens: TokenCounter
) -> list[_Section]:
    """Move a short section intro into the subsection that follows it.

    A one-line intro such as "The onscreen keyboard lets you enter text when
    needed." would make a near-empty chunk that matches almost any question.
    It is merged into the section's first subsection when all of these hold:

    - it belongs to a section and has no subsection of its own;
    - the next group is a subsection of the same chapter and section;
    - it is at most ``intro_merge_max_tokens`` tokens long.

    A longer intro has real content and stays a chunk of its own.

    Args:
        sections: Groups from ``_group_sections``, in document order.
        config: Supplies ``intro_merge_max_tokens``.
        count_tokens: Token counter.

    Returns:
        The groups, with merged intros removed from the list.
    """
    merged: list[_Section] = []
    for index, section in enumerate(sections):
        following = sections[index + 1] if index + 1 < len(sections) else None
        is_intro = (
            following is not None
            and section.section
            and not section.subsection
            and following.subsection
            and (following.chapter, following.section) == (section.chapter, section.section)
        )
        intro_tokens = count_tokens(_join(p.text for p in section.paragraphs))
        if is_intro and intro_tokens <= config.intro_merge_max_tokens:
            following.paragraphs[:0] = section.paragraphs
            continue
        merged.append(section)
    return merged


# --- 3-6. Split long sections, add pages, build chunks ---------------------


def _chunk_section(
    section: _Section, source: str, config: ChunkerConfig, count_tokens: TokenCounter
) -> list[Chunk]:
    """Turn one section into one or more chunks.

    1. Work out the budget: ``max_tokens`` minus the breadcrumb's tokens,
       because the breadcrumb is part of every chunk.
    2. Join the section's paragraphs, remembering where each one starts and
       which page it is on.
    3. Keep the text whole if it fits the budget; otherwise split it with
       ``RecursiveCharacterTextSplitter``.
    4. Find each piece in the section text and map its first and last
       characters to pages.
    5. Build a ``Chunk`` from each piece.

    Args:
        section: The section to chunk.
        source: File name stored with every chunk.
        config: Size limits.
        count_tokens: Token counter.

    Returns:
        The section's chunks, in reading order.
    """
    header = section.path + PARAGRAPH_SEPARATOR
    budget = config.max_tokens - count_tokens(header)
    joined = _section_text(section.paragraphs)
    if count_tokens(joined.text) <= budget:
        pieces = [joined.text]
    else:
        pieces = _splitter(budget, config.overlap_tokens, count_tokens).split_text(joined.text)
    positions = _locate(joined.text, pieces)
    return [
        _make_chunk(section, piece, start, joined, index, len(pieces), source, header, count_tokens)
        for index, (piece, start) in enumerate(zip(pieces, positions, strict=True))
    ]


def _section_text(paragraphs: list[Block]) -> _SectionText:
    """Join paragraphs with blank lines, recording where each one starts.

    Args:
        paragraphs: The section's paragraph blocks, in reading order.

    Returns:
        The joined text and, for each paragraph, its start position and page.
    """
    starts: list[int] = []
    position = 0
    for paragraph in paragraphs:
        starts.append(position)
        position += len(paragraph.text) + len(PARAGRAPH_SEPARATOR)
    return _SectionText(
        text=_join(p.text for p in paragraphs),
        starts=starts,
        pages=[p.page for p in paragraphs],
        labels=[p.page_label for p in paragraphs],
    )


def _splitter(
    budget: int, overlap: int, count_tokens: TokenCounter
) -> RecursiveCharacterTextSplitter:
    """Configure LangChain's splitter for one section.

    - Sizes are measured with ``count_tokens`` (the embedding model's
      tokenizer in production), so ``budget`` and ``overlap`` are in tokens.
    - Separators are tried in order: paragraph, line, sentence, word,
      character. A piece is cut at the coarsest one that makes it fit, so
      paragraphs stay whole whenever possible.
    - ``keep_separator="end"`` keeps a sentence's full stop with that
      sentence instead of moving it to the start of the next piece.
    - The overlap is capped at half the budget, which the splitter requires
      even when a very long breadcrumb leaves a small budget.

    Args:
        budget: Largest piece size, in tokens, once the breadcrumb is counted.
        overlap: Tokens of the previous piece to repeat at the start of the next.
        count_tokens: Token counter.

    Returns:
        A splitter for this section's budget.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=budget,
        chunk_overlap=min(overlap, budget // 2),
        length_function=count_tokens,
        separators=SPLIT_SEPARATORS,
        keep_separator="end",
    )


def _locate(text: str, pieces: list[str]) -> list[int]:
    """Find where each piece starts in the section text.

    The splitter returns plain strings in reading order, each starting after
    the previous one starts (an overlap starts inside the previous piece, but
    still later than it). So each piece is searched for from just after the
    previous piece's start.

    LangChain's own ``add_start_index`` option is not used: it subtracts the
    overlap, a number of tokens here, from a character position, so with a
    token-based length function its search can start too late and return -1.

    Args:
        text: The section's joined text.
        pieces: The splitter's output for that text.

    Returns:
        The start position of each piece.

    Raises:
        ValueError: if a piece cannot be found, which would mean the splitter
            changed the text; pages could not be assigned reliably.
    """
    positions: list[int] = []
    search_from = 0
    for piece in pieces:
        position = text.find(piece, search_from)
        if position < 0:
            raise ValueError(f"split piece not found in its section: {piece[:60]!r}")
        positions.append(position)
        search_from = position + 1
    return positions


def _make_chunk(
    section: _Section,
    piece: str,
    start: int,
    joined: _SectionText,
    index: int,
    total: int,
    source: str,
    header: str,
    count_tokens: TokenCounter,
) -> Chunk:
    """Build the final ``Chunk`` from one piece of a section.

    The breadcrumb is put in front of the piece to make ``text``, the string
    that is embedded. The page range comes from the pages of the piece's
    first and last characters, so a piece crossing a page break is cited as,
    for example, pp. 151–152, and an overlap repeated from the previous page
    counts that page too. ``token_count`` is measured on the final text.

    Args:
        section: The section the piece belongs to.
        piece: The piece's text.
        start: Where the piece starts in the section text.
        joined: The section text with its page map.
        index: 0-based position of the piece within the section.
        total: Number of pieces in the section.
        source: File name stored with the chunk.
        header: The breadcrumb followed by a paragraph break.
        count_tokens: Token counter.

    Returns:
        The finished chunk.
    """
    page_start, label_start = joined.page_at(start)
    page_end, label_end = joined.page_at(start + len(piece) - 1)
    text = header + piece
    return Chunk(
        chunk_id=_chunk_id(source, section, index),
        source=source,
        text=text,
        body=piece,
        chapter=section.chapter,
        section=section.section,
        subsection=section.subsection,
        section_path=section.path,
        page_start=page_start,
        page_end=page_end,
        page_label_start=label_start,
        page_label_end=label_end,
        chunk_index=index,
        chunks_in_section=total,
        token_count=count_tokens(text),
    )


def _chunk_id(source: str, section: _Section, index: int) -> str:
    """Return a stable chunk ID: the same PDF and settings always give the same IDs.

    The ID is a name-based UUID (``uuid5``) of the file name, the section's
    position, its breadcrumb and the piece's index; Qdrant accepts only UUIDs or
    unsigned integers as point IDs. The position keeps IDs unique when the same
    heading (e.g. "Settings") appears in several chapters. Stable IDs make
    re-ingesting repeatable and let tests and evaluation results refer to a
    chunk by ID.
    """
    key = f"{source}|{section.ordinal}|{section.path}|{index}"
    return str(uuid.uuid5(CHUNK_ID_NAMESPACE, key))


def _join(texts: Iterable[str]) -> str:
    """Join paragraphs with a blank line between them."""
    return PARAGRAPH_SEPARATOR.join(texts)
