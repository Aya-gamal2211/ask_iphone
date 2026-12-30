"""Parse a PDF into an ordered list of headings and paragraphs.

The iPhone User Guide has no bookmarks, so its structure is read from font
styling instead. The parser learns a *font profile* from the document itself:

* the body text size and font family are the ones that cover the most characters;
* heading levels are the larger, heavier sizes that recur across several pages
  (here 20 pt chapters, 14 pt sections and 12 pt subsections).

It then removes text that would pollute retrieval:

* running headers and footers (small text in the page margins that repeats
  across pages, such as "Chapter 3 Basics 25"); the printed page number found
  there is kept as the page label used in citations;
* figure callouts, which are set in a different, smaller font and appear twice;
* icon and symbol glyphs that render as stray characters;
* decorative chapter numerals, and the vertical "Appendix" label printed
  beside each appendix letter (the guide's only rotated text);
* front matter and the table of contents, which would otherwise match almost
  every query.

The output keeps reading order and the page of every block, which the chunker
needs to build citations.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path

import pymupdf

PROFILE_SIZE_PRECISION = 1  # decimal places used to compare font sizes
SPAN_FLAG_BOLD = 16  # PyMuPDF span flag bit for bold text
ROTATION_TOLERANCE = 0.01  # sine of the angle below which a line counts as horizontal
_SPACES = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?)\]])")
_LEADING_BULLETS = re.compile(r"^[•●▪◦]+\s*")
_SUBSET_PREFIX = re.compile(r"^[A-Z]{6}\+")


class BlockKind(StrEnum):
    """Role of a parsed block in the document structure."""

    CHAPTER = "chapter"
    SECTION = "section"
    SUBSECTION = "subsection"
    PARAGRAPH = "paragraph"


HEADING_KINDS: tuple[BlockKind, ...] = (BlockKind.CHAPTER, BlockKind.SECTION, BlockKind.SUBSECTION)


@dataclass(frozen=True)
class Block:
    """A heading or a paragraph, in reading order.

    Attributes:
        kind: Heading level or paragraph.
        text: Cleaned text.
        page: 1-based PDF page number.
        page_label: Page number printed on the page, or ``page`` if none was found.
        starts_with_bold: True if the paragraph opens with bold text, such as the
            task lead-in "Turn iPhone on." The chunker prefers to split there.
    """

    kind: BlockKind
    text: str
    page: int
    page_label: str
    starts_with_bold: bool = False


@dataclass(frozen=True)
class FontProfile:
    """Font sizes that identify body text and each heading level."""

    body_size: float
    body_family: str
    heading_sizes: tuple[float, ...]  # largest first: chapter, section, subsection

    def heading_kind(self, size: float) -> BlockKind | None:
        """Return the heading level for a font size, or None for non-heading sizes."""
        if size in self.heading_sizes:
            return HEADING_KINDS[self.heading_sizes.index(size)]
        return None


@dataclass(frozen=True)
class ParserConfig:
    """Heuristics for reading structure from font styling."""

    max_heading_levels: int = len(HEADING_KINDS)
    min_heading_pages: int = 3  # a heading size must recur; rules out the cover title
    margin_fraction: float = 0.08  # top/bottom share of the page treated as margin
    min_running_pages: int = 3  # margin text at the same height this often is a header/footer
    running_band_points: float = 4.0  # height tolerance when matching header/footer positions
    max_marker_chars: int = 2  # large text this short is a chapter label ("3", "B")
    skipped_chapters: frozenset[str] = frozenset({"contents", "table of contents"})
    symbol_font_markers: tuple[str, ...] = ("icon", "symbol", "dingbat", "wingding")
    heavy_font_markers: tuple[str, ...] = ("medium", "semibold", "bold", "black", "heavy")


@dataclass
class ParsedDocument:
    """Result of parsing one PDF."""

    source: str
    page_count: int
    profile: FontProfile
    blocks: list[Block]
    dropped: Counter[str] = field(default_factory=Counter)  # reason -> line count


@dataclass(frozen=True)
class _Line:
    """One visual line of text with the style of most of its characters."""

    text: str
    size: float
    family: str
    heavy: bool
    starts_heavy: bool
    page_index: int
    block_no: int
    y0: float
    y1: float
    page_height: float
    rotated: bool = False  # text not running left to right, e.g. a vertical side label


def parse_pdf(path: str | Path, config: ParserConfig | None = None) -> ParsedDocument:
    """Parse a PDF file into headings and paragraphs.

    Args:
        path: Path to the PDF.
        config: Parsing heuristics; defaults suit the iPhone User Guide.

    Returns:
        The parsed document, with the learned font profile and counts of what
        was removed and why.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the PDF contains no extractable text (for example, a scan).
    """
    config = config or ParserConfig()
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    with pymupdf.open(path) as doc:
        page_count = doc.page_count
        lines, dropped = _extract_lines(doc, config)

    if not lines:
        raise ValueError(f"No extractable text in {path.name}; a scanned PDF needs OCR first.")

    profile = _detect_profile(lines, config)
    running, page_labels = _find_running_text(lines, profile, config)
    blocks = _build_blocks(lines, profile, running, page_labels, dropped, config)
    blocks = _drop_front_matter(blocks, config, dropped)
    return ParsedDocument(path.name, page_count, profile, blocks, dropped)


# --- Step 1: extract lines -------------------------------------------------


def _extract_lines(doc: pymupdf.Document, config: ParserConfig) -> tuple[list[_Line], Counter]:
    """Read every text line with its dominant font, skipping symbol glyphs."""
    lines: list[_Line] = []
    dropped: Counter[str] = Counter()
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    for page in doc:
        seen: set[tuple[str, int, int]] = set()
        for block in page.get_text("dict", flags=flags)["blocks"]:
            for raw in block.get("lines", []):
                spans = [s for s in raw["spans"] if not _is_symbol_font(s["font"], config)]
                text = _normalise("".join(s["text"] for s in spans))
                if not text:
                    if raw["spans"]:
                        dropped["symbol glyph"] += 1
                    continue
                x0, y0, _, y1 = raw["bbox"]
                key = (text, round(x0), round(y0))
                if key in seen:  # identical text drawn twice at the same spot
                    dropped["duplicate"] += 1
                    continue
                seen.add(key)
                main = max(spans, key=lambda s: len(s["text"].strip()))
                lines.append(
                    _Line(
                        text=text,
                        size=round(main["size"], PROFILE_SIZE_PRECISION),
                        family=_family(main["font"]),
                        heavy=_is_heavy(main, config),
                        starts_heavy=_is_heavy(_first_visible(spans), config),
                        page_index=page.number,
                        block_no=block["number"],
                        y0=y0,
                        y1=y1,
                        page_height=page.rect.height,
                        rotated=_is_rotated(raw["dir"]),
                    )
                )
    return lines, dropped


def _first_visible(spans: list[dict]) -> dict:
    """Return the first span that contains visible text."""
    return next(s for s in spans if s["text"].strip())


def _is_rotated(direction: tuple[float, float]) -> bool:
    """True if a line does not run left to right.

    PyMuPDF gives each line's writing direction as (cos, sin) of its angle;
    normal text is (1, 0). In this guide the only rotated text is the
    decorative vertical "Appendix" label beside each appendix letter.
    """
    cos, sin = direction
    return cos <= 0 or abs(sin) > ROTATION_TOLERANCE


def _is_symbol_font(font: str, config: ParserConfig) -> bool:
    name = font.lower()
    return any(marker in name for marker in config.symbol_font_markers)


def _is_heavy(span: dict, config: ParserConfig) -> bool:
    name = span["font"].lower()
    return bool(span["flags"] & SPAN_FLAG_BOLD) or any(
        marker in name for marker in config.heavy_font_markers
    )


def _family(font: str) -> str:
    """'ABCDEF+MyriadSet-Semibold' -> 'MyriadSet'."""
    return _SUBSET_PREFIX.sub("", font).split("-")[0].split(",")[0]


def _normalise(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u202f", " ").replace("\u00ad", "")
    return _SPACES.sub(" ", text).strip()


# --- Step 2: learn the font profile ----------------------------------------


def _detect_profile(lines: list[_Line], config: ParserConfig) -> FontProfile:
    """Find the body style and the heading sizes from the document's own fonts."""
    chars_by_style: Counter[tuple[float, str]] = Counter()
    for line in lines:
        chars_by_style[(line.size, line.family)] += len(line.text)
    body_size, body_family = chars_by_style.most_common(1)[0][0]

    pages_by_size: defaultdict[float, set[int]] = defaultdict(set)
    for line in lines:
        if line.size > body_size and line.heavy and not _is_chapter_marker(line, body_size, config):
            pages_by_size[line.size].add(line.page_index)
    candidates = sorted(
        (size for size, pages in pages_by_size.items() if len(pages) >= config.min_heading_pages),
        reverse=True,
    )
    return FontProfile(body_size, body_family, tuple(candidates[: config.max_heading_levels]))


def _is_chapter_marker(line: _Line, body_size: float, config: ParserConfig) -> bool:
    """True for large decorative chapter labels such as '3' or appendix 'B'."""
    return line.size > body_size and len(line.text) <= config.max_marker_chars


# --- Step 3: find running headers/footers and page labels ------------------


def _find_running_text(
    lines: list[_Line], profile: FontProfile, config: ParserConfig
) -> tuple[set[_Line], dict[int, str]]:
    """Identify headers and footers: small margin text at a recurring position.

    Matching on position rather than wording matters here: the footer reads
    "Chapter 4 Siri" on one chapter and "Chapter 9 Messages" on the next, so a
    short chapter's footer text repeats on only one or two pages, but it always
    sits at the same height.

    Returns:
        The running header/footer lines, and the printed page number found in
        them for each page index.
    """
    in_margin = [
        line for line in lines if _in_margin(line, config) and line.size < profile.body_size
    ]
    pages_by_band: defaultdict[int, set[int]] = defaultdict(set)
    for line in in_margin:
        pages_by_band[_band(line, config)].add(line.page_index)

    running: set[_Line] = set()
    labels: dict[int, str] = {}
    for line in in_margin:
        if len(pages_by_band[_band(line, config)]) >= config.min_running_pages:
            running.add(line)
            if line.text.isdigit():
                labels[line.page_index] = line.text
    return running, labels


def _band(line: _Line, config: ParserConfig) -> int:
    """Vertical position bucket, so lines at the same height on different pages match."""
    return round(line.y0 / config.running_band_points)


def _in_margin(line: _Line, config: ParserConfig) -> bool:
    margin = line.page_height * config.margin_fraction
    return line.y1 <= margin or line.y0 >= line.page_height - margin


# --- Step 4: classify lines and group them into blocks ---------------------


def _build_blocks(
    lines: list[_Line],
    profile: FontProfile,
    running: set[_Line],
    page_labels: dict[int, str],
    dropped: Counter[str],
    config: ParserConfig,
) -> list[Block]:
    """Turn lines into headings and paragraphs, removing noise.

    Consecutive body lines from the same PDF text block form one paragraph.
    A heading that wraps onto a second line in the same text block is joined.
    """
    blocks: list[Block] = []
    paragraph: list[_Line] = []
    last_heading_key: tuple[BlockKind, int, int] | None = None

    def flush() -> None:
        if paragraph:
            blocks.append(_paragraph(paragraph, page_labels))
            paragraph.clear()

    for line in lines:
        reason = _noise_reason(line, profile, running, config)
        if reason:
            dropped[reason] += 1
            continue

        kind = profile.heading_kind(line.size) if line.heavy else None
        if kind is None:
            if paragraph and _text_block(paragraph[-1]) != _text_block(line):
                flush()
            paragraph.append(line)
            last_heading_key = None
            continue

        flush()
        key = (kind, *_text_block(line))
        if key == last_heading_key:  # wrapped heading: same level, same text block
            blocks[-1] = replace(blocks[-1], text=f"{blocks[-1].text} {line.text}")
        else:
            blocks.append(Block(kind, line.text, line.page_index + 1, _label(line, page_labels)))
        last_heading_key = key
    flush()
    return blocks


def _text_block(line: _Line) -> tuple[int, int]:
    """Identify the PDF text block a line belongs to."""
    return line.page_index, line.block_no


def _noise_reason(
    line: _Line, profile: FontProfile, running: set[_Line], config: ParserConfig
) -> str | None:
    """Return why a line should be dropped, or None to keep it."""
    if line in running:
        return "running header/footer"
    if line.rotated:
        return "rotated label"
    if line.family != profile.body_family and line.size < profile.body_size:
        return "figure callout"
    if _is_chapter_marker(line, profile.body_size, config):
        return "chapter marker"
    return None


def _paragraph(lines: list[_Line], page_labels: dict[int, str]) -> Block:
    first = lines[0]
    text = _LEADING_BULLETS.sub("• ", _SPACE_BEFORE_PUNCT.sub(r"\1", _join_lines(lines)))
    return Block(
        BlockKind.PARAGRAPH,
        text,
        first.page_index + 1,
        _label(first, page_labels),
        starts_with_bold=first.starts_heavy,
    )


def _join_lines(lines: list[_Line]) -> str:
    """Join wrapped lines with spaces.

    A line ending in a hyphen is a compound word broken at the line end
    ("double-" + "tap"), so the next line is joined without a space and the
    hyphen is kept. This guide uses no soft hyphenation, so nothing is removed.
    """
    text = lines[0].text
    for line in lines[1:]:
        text += line.text if text.endswith("-") else f" {line.text}"
    return text


def _label(line: _Line, page_labels: dict[int, str]) -> str:
    return page_labels.get(line.page_index, str(line.page_index + 1))


# --- Step 5: drop front matter and the table of contents -------------------


def _drop_front_matter(blocks: list[Block], config: ParserConfig, dropped: Counter) -> list[Block]:
    """Keep only blocks inside real chapters.

    Text before the first chapter (the cover) and chapters such as "Contents"
    are removed: a table of contents lists every topic, so it would be
    retrieved for almost any question while answering none of them.
    """
    kept: list[Block] = []
    keep = False
    for block in blocks:
        if block.kind == BlockKind.CHAPTER:
            keep = block.text.lower() not in config.skipped_chapters
        if keep:
            kept.append(block)
        else:
            dropped["front matter / contents"] += 1
    return kept
