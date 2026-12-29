"""Turn parsed blocks into retrieval chunks.

Strategy: structure-aware chunking, chosen from the measured shape of the guide
(section median about 170 tokens, 90th percentile about 420, maximum about 1,800).

1. **Split at the finest heading.** The author already marked topic boundaries
   with chapter, section and subsection headings, so they are used directly.
2. **Merge short intros.** A one-line section intro ("The onscreen keyboard lets
   you enter text when needed.") is moved into the section's first subsection
   instead of becoming a near-empty chunk.
3. **Split only long sections, into balanced pieces.** About 95% of sections fit
   in one chunk. A longer one is cut between paragraphs (each paragraph is a
   self-contained instruction in this guide) into pieces of similar size, so
   there is no tiny leftover piece.
4. **Overlap only inside a split section.** Each later piece repeats the last
   sentences of the previous one, so a step is never separated from the
   sentence that introduces it. Separate sections get no overlap: the heading
   already separates the topics.
5. **Prepend the breadcrumb** ("Basics > Type text > Enter text") to the text
   that is embedded, so short chunks still say what they are about.

Every chunk records its page range and heading path, which the chatbot prints as
the citation.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import lru_cache

from ask_iphone.ingestion.pdf_parser import Block, BlockKind

TokenCounter = Callable[[str], int]

EMBEDDING_ENCODING = "cl100k_base"  # tokenizer used by OpenAI text-embedding-3 models
BREADCRUMB_SEPARATOR = " > "
PARAGRAPH_SEPARATOR = "\n\n"
CHUNK_ID_LENGTH = 16  # hex characters of the SHA-256 digest
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+(?=[\"“(•A-Z0-9])")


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

        Pinecone does not accept nulls, so missing headings are empty strings.
        """
        return {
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
class _Unit:
    """A paragraph or sentence: the smallest piece the splitter moves around."""

    text: str
    page: int
    page_label: str
    tokens: int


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
    short intros, then split each section into chunks (balanced pieces,
    overlap, breadcrumb).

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


# --- 3-5. Split long sections, add overlap, build chunks -------------------


def _chunk_section(
    section: _Section, source: str, config: ChunkerConfig, count_tokens: TokenCounter
) -> list[Chunk]:
    """Turn one section into one or more chunks.

    1. Work out the budget: ``max_tokens`` minus the breadcrumb's tokens,
       because the breadcrumb is part of every chunk.
    2. Break the section into units (paragraphs, or sentences when a
       paragraph alone is too long).
    3. Pack the units into balanced pieces. A section that fits stays one piece.
    4. Start every piece after the first with the last sentences of the
       previous one (the overlap), shortened if it would push the piece over
       the budget.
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
    units = _units(section.paragraphs, budget, count_tokens)
    pieces = _balanced_pieces(units, budget, config.overlap_tokens)
    with_overlap = [pieces[0]]
    for previous, piece in zip(pieces, pieces[1:], strict=False):
        room = budget - sum(unit.tokens for unit in piece)  # never push a piece over the limit
        limit = min(config.overlap_tokens, room)
        with_overlap.append(_overlap(previous, limit, count_tokens) + piece)
    return [
        _make_chunk(section, piece, index, len(with_overlap), source, header, count_tokens)
        for index, piece in enumerate(with_overlap)
    ]


def _units(paragraphs: list[Block], budget: int, count_tokens: TokenCounter) -> list[_Unit]:
    """Break a section into units: the smallest pieces the splitter may move.

    A unit is normally a whole paragraph, because each paragraph in the guide
    is one self-contained instruction and splitting only between paragraphs
    keeps instructions whole. Only a paragraph longer than the budget is
    broken into sentences (and a sentence still too long, into words).

    Args:
        paragraphs: The section's paragraph blocks.
        budget: Tokens available for text in one chunk.
        count_tokens: Token counter.

    Returns:
        Units in reading order, each no larger than ``budget`` and carrying
        the page it came from.
    """
    units: list[_Unit] = []
    for paragraph in paragraphs:
        tokens = _unit_tokens(paragraph.text, count_tokens)
        if tokens <= budget:
            units.append(_Unit(paragraph.text, paragraph.page, paragraph.page_label, tokens))
            continue
        for sentence in _sentences(paragraph.text):
            units.extend(
                _Unit(part, paragraph.page, paragraph.page_label, _unit_tokens(part, count_tokens))
                for part in _fit(sentence, budget, count_tokens)
            )
    return units


def _unit_tokens(text: str, count_tokens: TokenCounter) -> int:
    """Count a unit's tokens, including the paragraph break that follows it.

    Units are later joined with a blank line, and those newline characters
    are tokens too. Counting them here keeps the sum of the units close to the size of
    the joined chunk, so pieces planned under the budget stay under it.
    """
    return count_tokens(text + PARAGRAPH_SEPARATOR)


def _fit(sentence: str, budget: int, count_tokens: TokenCounter) -> list[str]:
    """Return the sentence whole, or cut it by words if even it is too long.

    The last-resort fallback, so that no input can produce an over-size
    chunk. It never triggers on the iPhone guide.

    Args:
        sentence: One sentence.
        budget: Tokens available for text in one chunk.
        count_tokens: Token counter.

    Returns:
        ``[sentence]``, or consecutive word runs that each fit the budget.
    """
    if _unit_tokens(sentence, count_tokens) <= budget:
        return [sentence]
    parts: list[str] = []
    words: list[str] = []
    for word in sentence.split():
        if words and _unit_tokens(" ".join([*words, word]), count_tokens) > budget:
            parts.append(" ".join(words))
            words = []
        words.append(word)
    if words:
        parts.append(" ".join(words))
    return parts


def _balanced_pieces(units: list[_Unit], budget: int, overlap: int) -> list[list[_Unit]]:
    """Split units into the fewest pieces, making the largest piece as small as possible.

    The number of pieces is the minimum that fits, leaving room for the overlap
    that later pieces carry. A binary search then finds the smallest size cap
    that still packs the units into that many pieces, so the pieces come out
    roughly equal instead of full pieces followed by a small leftover.

    Example: the safety section packed greedily gives 342 / 487 / 447 / 108
    tokens; balanced, it gives 353 / 456 / 430 / 403.

    Args:
        units: The section's units, in reading order.
        budget: Tokens available for text in one chunk.
        overlap: Tokens reserved in each later piece for the overlap.

    Returns:
        The pieces, each a list of consecutive units. A section that fits in
        the budget is returned as a single piece.
    """
    total = sum(unit.tokens for unit in units)
    if total <= budget:
        return [units]
    capacity = budget - overlap
    largest = max(unit.tokens for unit in units)
    count = math.ceil(total / capacity)
    while len(_pack(units, max(capacity, largest))) > count:
        count += 1  # paragraph boundaries can force one more piece
    low, high = largest, max(capacity, largest)
    while low < high:
        cap = (low + high) // 2
        if len(_pack(units, cap)) <= count:
            high = cap
        else:
            low = cap + 1
    return _pack(units, low)


def _pack(units: list[_Unit], cap: int) -> list[list[_Unit]]:
    """Fill pieces in order, starting a new one when the next unit would exceed ``cap``.

    A simple greedy packer. ``_balanced_pieces`` calls it repeatedly with
    different caps to find the smallest cap that gives the wanted number of
    pieces.

    Args:
        units: Units in reading order.
        cap: Largest size, in tokens, a piece may reach.

    Returns:
        The pieces, each a list of consecutive units.
    """
    pieces: list[list[_Unit]] = [[]]
    size = 0
    for unit in units:
        if pieces[-1] and size + unit.tokens > cap:
            pieces.append([])
            size = 0
        pieces[-1].append(unit)
        size += unit.tokens
    return pieces


def _overlap(previous: list[_Unit], limit: int, count_tokens: TokenCounter) -> list[_Unit]:
    """The last whole sentences of the previous piece, up to ``limit`` tokens.

    The overlap is repeated at the start of the next piece, so a step is never
    separated from the sentence that introduces it. Rules:

    - only whole sentences, never half of one;
    - taken backwards from the very end, with no gaps: once it stops inside a
      paragraph it does not skip back to an earlier one;
    - sentences from the same paragraph stay together as one paragraph;
    - each sentence keeps its original page, so citations stay correct.

    Args:
        previous: The units of the previous piece.
        limit: Most tokens the overlap may use.
        count_tokens: Token counter.

    Returns:
        Units to put at the start of the next piece; empty if even the last
        sentence is longer than ``limit``.
    """
    tail: list[_Unit] = []
    used = 0
    for unit in reversed(previous):
        kept: list[str] = []
        for sentence in reversed(_sentences(unit.text)):
            tokens = _unit_tokens(" ".join([sentence, *kept]), count_tokens)
            if used + tokens > limit:
                break
            kept.insert(0, sentence)
        if not kept:
            break
        text = " ".join(kept)
        tail.insert(0, _Unit(text, unit.page, unit.page_label, _unit_tokens(text, count_tokens)))
        used += tail[0].tokens
        if len(kept) < len(_sentences(unit.text)):
            break  # stopped inside this paragraph: do not skip back past it
    return tail


def _make_chunk(
    section: _Section,
    units: list[_Unit],
    index: int,
    total: int,
    source: str,
    header: str,
    count_tokens: TokenCounter,
) -> Chunk:
    """Build the final ``Chunk`` from one piece of a section.

    The units' texts are joined into ``body``, and the breadcrumb is put in
    front to make ``text``, the string that is embedded. The page range runs
    from the lowest to the highest page among the units, so a chunk crossing a
    page break is cited as, for example, pp. 151–152. ``token_count`` is
    measured on the final text rather than added up from the units.

    Args:
        section: The section the piece belongs to.
        units: The piece's units, overlap included.
        index: 0-based position of the piece within the section.
        total: Number of pieces in the section.
        source: File name stored with the chunk.
        header: The breadcrumb followed by a paragraph break.
        count_tokens: Token counter.

    Returns:
        The finished chunk.
    """
    body = _join(unit.text for unit in units)
    text = header + body
    first = min(units, key=lambda unit: unit.page)
    last = max(units, key=lambda unit: unit.page)
    return Chunk(
        chunk_id=_chunk_id(source, section, index),
        source=source,
        text=text,
        body=body,
        chapter=section.chapter,
        section=section.section,
        subsection=section.subsection,
        section_path=section.path,
        page_start=first.page,
        page_end=last.page,
        page_label_start=first.page_label,
        page_label_end=last.page_label,
        chunk_index=index,
        chunks_in_section=total,
        token_count=count_tokens(text),
    )


def _chunk_id(source: str, section: _Section, index: int) -> str:
    """Return a stable chunk ID: the same PDF and settings always give the same IDs.

    The ID is the first 16 hex characters of a SHA-256 hash of the file name,
    the section's position, its breadcrumb and the piece's index. The position
    keeps IDs unique when the same heading (e.g. "Settings") appears in
    several chapters. Stable IDs make re-ingesting repeatable and let tests
    and evaluation results refer to a chunk by ID.
    """
    key = f"{source}|{section.ordinal}|{section.path}|{index}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:CHUNK_ID_LENGTH]


def _sentences(text: str) -> list[str]:
    """Split text into sentences.

    A sentence ends at ".", "!", "?" or "…" followed by whitespace and a
    capital letter, digit, quote, bracket or bullet. This suits the guide's
    plain style; an abbreviation such as "e.g. Apple" would be split wrongly,
    which only affects overlap and over-long paragraphs.
    """
    return [part for part in _SENTENCE_END.split(text) if part]


def _join(texts: Iterable[str]) -> str:
    """Join paragraphs with a blank line between them."""
    return PARAGRAPH_SEPARATOR.join(texts)
