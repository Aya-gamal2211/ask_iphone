"""Tests for the font-based PDF parser.

A small synthetic PDF reproduces the layout features of the iPhone User Guide
(cover, contents, chapter numerals, three heading levels, footers with printed
page numbers, figure callouts, icon glyphs, bold task lead-ins), so the tests
need neither network access nor the real PDF, which is not in the repository.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from ask_iphone.ingestion.pdf_parser import Block, BlockKind, ParsedDocument, parse_pdf

BODY = "helv"  # Helvetica
BOLD = "hebo"  # Helvetica-Bold
CALLOUT = "cour"  # Courier: a different font family, as figure labels use
SYMBOL = "symb"  # Symbol: icon glyphs
LEFT = 72
FOOTER_Y = 815  # inside the bottom margin of an A4 page (842 pt)

FILLER = "This sentence is ordinary body text that explains how the feature works."


def _text(page: pymupdf.Page, y: float, text: str, size: float, font: str = BODY) -> None:
    page.insert_text((LEFT, y), text, fontsize=size, fontname=font)


def _footer(page: pymupdf.Page, chapter: str, printed: str) -> None:
    _text(page, FOOTER_Y, chapter, 8)
    page.insert_text((500, FOOTER_Y), printed, fontsize=8, fontname=BOLD)


def _build_guide(path: Path) -> Path:
    doc = pymupdf.open()

    cover = doc.new_page()
    _text(cover, 200, "My Phone Guide", 30, BOLD)

    contents = doc.new_page()
    _text(contents, 100, "Contents", 20, BOLD)
    _text(contents, 140, "Getting Started 1\nBasics 3", 10)

    p3 = doc.new_page()
    _text(p3, 90, "1", 40, BOLD)  # decorative chapter numeral
    _text(p3, 130, "Getting Started", 20, BOLD)
    _text(p3, 170, "Install the SIM card", 14, BOLD)
    _text(p3, 200, f"{FILLER}\nIt continues on a second line of the same paragraph.", 10)
    _text(p3, 260, "Remove the tray", 12, BOLD)
    lead = "Turn it on. "
    _text(p3, 290, lead, 10, BOLD)
    p3.insert_text(
        (LEFT + pymupdf.get_text_length(lead, fontname=BOLD, fontsize=10), 290),
        "Press and hold the side button.",
        fontsize=10,
        fontname=BODY,
    )
    _text(p3, 330, "SIM tray", 7, CALLOUT)  # figure callout
    _text(p3, 360, "\u00b7", 20, SYMBOL)  # icon glyph at heading size
    _footer(p3, "Chapter 1 Getting Started", "1")

    p4 = doc.new_page()
    _text(p4, 120, "Connect to Wi-Fi", 14, BOLD)
    _text(p4, 150, "Join a network", 12, BOLD)
    _text(p4, 180, f"{FILLER}\nTo join, double-\ntap the network name.", 10)
    _footer(p4, "Chapter 1 Getting Started", "2")

    p5 = doc.new_page()
    _text(p5, 90, "B", 40, BOLD)  # appendix letter, also decorative
    # vertical side label next to the letter, as on the guide's appendix pages
    p5.insert_text((LEFT + 40, 100), "Appendix", fontsize=10, fontname=BOLD, rotate=90)
    _text(p5, 130, "Basics", 20, BOLD)
    _text(p5, 170, "Use gestures", 14, BOLD)
    _text(p5, 200, "Tap and swipe", 12, BOLD)
    _text(p5, 230, f"{FILLER}\nSee Appendix B for the safety information.", 10)
    _footer(p5, "Chapter 2 Basics", "3")

    path = path / "guide.pdf"
    doc.save(path)
    doc.close()
    return path


@pytest.fixture(scope="module")
def parsed(tmp_path_factory: pytest.TempPathFactory) -> ParsedDocument:
    return parse_pdf(_build_guide(tmp_path_factory.mktemp("pdf")))


def _texts(doc: ParsedDocument) -> list[str]:
    return [block.text for block in doc.blocks]


def _find(doc: ParsedDocument, text: str) -> Block:
    return next(block for block in doc.blocks if block.text.startswith(text))


def test_learns_body_and_heading_sizes(parsed: ParsedDocument) -> None:
    assert parsed.profile.body_size == 10.0
    assert parsed.profile.body_family == "Helvetica"
    # 30 pt cover title (one page) and 40 pt numerals/letters are not headings
    assert parsed.profile.heading_sizes == (20.0, 14.0, 12.0)


def test_heading_levels_follow_font_size(parsed: ParsedDocument) -> None:
    headings = [(b.kind, b.text) for b in parsed.blocks if b.kind != BlockKind.PARAGRAPH]
    assert headings == [
        (BlockKind.CHAPTER, "Getting Started"),
        (BlockKind.SECTION, "Install the SIM card"),
        (BlockKind.SUBSECTION, "Remove the tray"),
        (BlockKind.SECTION, "Connect to Wi-Fi"),
        (BlockKind.SUBSECTION, "Join a network"),
        (BlockKind.CHAPTER, "Basics"),
        (BlockKind.SECTION, "Use gestures"),
        (BlockKind.SUBSECTION, "Tap and swipe"),
    ]


def test_cover_and_contents_are_dropped(parsed: ParsedDocument) -> None:
    assert parsed.blocks[0].text == "Getting Started"
    assert not any("My Phone Guide" in t or t == "Contents" for t in _texts(parsed))
    assert parsed.dropped["front matter / contents"] > 0


def test_noise_is_removed(parsed: ParsedDocument) -> None:
    texts = _texts(parsed)
    assert not any(t.startswith("Chapter ") for t in texts), "running footer leaked"
    assert "SIM tray" not in texts, "figure callout leaked"
    assert not any(t in {"1", "2", "3", "B"} for t in texts), "numeral or page number leaked"
    assert parsed.dropped["figure callout"] == 1
    assert parsed.dropped["chapter marker"] == 2


def test_vertical_side_label_is_dropped_but_text_mentioning_it_is_kept(
    parsed: ParsedDocument,
) -> None:
    texts = _texts(parsed)
    assert "Appendix" not in texts, "vertical side label leaked"
    assert parsed.dropped["rotated label"] == 1
    assert any("See Appendix B for the safety information." in t for t in texts)


def test_printed_page_number_becomes_the_label(parsed: ParsedDocument) -> None:
    block = _find(parsed, "Install the SIM card")
    assert block.page == 3  # PDF page
    assert block.page_label == "1"  # number printed in the footer


def test_wrapped_lines_join_into_one_paragraph(parsed: ParsedDocument) -> None:
    block = _find(parsed, FILLER)
    assert block.kind == BlockKind.PARAGRAPH
    assert block.text.endswith("It continues on a second line of the same paragraph.")


def test_hyphen_at_line_end_joins_without_space(parsed: ParsedDocument) -> None:
    assert "double-tap the network name." in _find(parsed, FILLER + " To join").text


def test_bold_lead_in_is_flagged(parsed: ParsedDocument) -> None:
    block = _find(parsed, "Turn it on.")
    assert block.text == "Turn it on. Press and hold the side button."
    assert block.starts_with_bold
    assert not _find(parsed, FILLER).starts_with_bold


REAL_GUIDE = Path(__file__).resolve().parents[1] / "data" / "iphone_user_guide_ios7.1.pdf"


@pytest.mark.skipif(not REAL_GUIDE.is_file(), reason="source PDF is not in the repository")
def test_real_guide_structure() -> None:
    doc = parse_pdf(REAL_GUIDE)
    chapters = [b.text for b in doc.blocks if b.kind == BlockKind.CHAPTER]
    assert doc.profile.heading_sizes == (20.0, 14.0, 12.0)
    assert len(chapters) == 36
    assert chapters[0] == "iPhone at a Glance"
    assert chapters[-1] == "Safety, Handling, & Support"
    assert doc.blocks[0].page == 8  # contents (pages 2-7) skipped
    assert all(b.page_label == str(b.page) for b in doc.blocks)
    texts = _texts(doc)
    assert not any(t.startswith(("Chapter ", "Appendix ")) for t in texts)
    assert "Appendix" not in texts  # vertical label on the four appendix openers
    assert doc.dropped["rotated label"] == 4
    assert any(t.startswith("Turn iPhone on. Press and hold") for t in texts)
    assert any(t.startswith("Cell signal You") for t in texts)  # table row kept


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_pdf(tmp_path / "missing.pdf")


def test_pdf_without_text_raises(tmp_path: Path) -> None:
    path = tmp_path / "scan.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(path)
    doc.close()
    with pytest.raises(ValueError, match="OCR"):
        parse_pdf(path)
