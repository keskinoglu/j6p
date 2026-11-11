"""Obfuscate sensitive text in a PDF while keeping its layout and text layer."""

import math
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from tools.obfuscation.replacement import (
    Replacer,
    is_offset_sequence,
    make_offset_sequence_replacer,
)
from tools.sensitive_data_detection import Finding, find_sensitive_data

REPLACEMENT_FONT = "helv"

# Glyph boxes span the font's full ascent and descent, so they overlap text on
# neighbouring lines; redacting only from baseline to cap height avoids that.
CAP_HEIGHT_PER_FONT_SIZE = 0.7


@dataclass(frozen=True)
class _Glyph:
    char: str
    bbox: pymupdf.Rect
    origin: pymupdf.Point
    direction: pymupdf.Point
    font_size: float
    color: int


@dataclass(frozen=True)
class _Replacement:
    redaction_area: pymupdf.Rect
    available_length: float
    origin: pymupdf.Point
    rotation: int
    font_size: float
    color: int
    text: str


def obfuscate_pdf(source: Path, destination: Path) -> list[Finding]:
    """Write an obfuscated copy of source; return findings still left in it."""
    replace = make_offset_sequence_replacer()  # one per document: same value, same fake
    with pymupdf.open(source) as document:
        for page in document:
            _obfuscate_page(page, replace)
        document.set_metadata({})
        document.del_xml_metadata()
        document.save(destination, garbage=4, deflate=True)

    with pymupdf.open(destination) as document:
        return [
            finding
            for page in document
            for finding in find_sensitive_data(page.get_text("text"))
            if not is_offset_sequence(finding.value)
        ]


def _obfuscate_page(page: pymupdf.Page, replace: Replacer) -> None:
    text, glyph_at = _page_text(_glyph_lines(page))
    replacements = [
        replacement
        for finding in find_sensitive_data(text)
        for replacement in _replacements(finding, glyph_at, replace)
    ]
    if not replacements:
        return

    for replacement in replacements:
        page.add_redact_annot(replacement.redaction_area, fill=False)
    page.apply_redactions(
        images=pymupdf.PDF_REDACT_IMAGE_NONE,
        graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
    )
    for replacement in replacements:
        page.insert_text(
            replacement.origin,
            replacement.text,
            fontname=REPLACEMENT_FONT,
            fontsize=_fitting_font_size(replacement),
            rotate=replacement.rotation,
            color=pymupdf.sRGB_to_pdf(replacement.color),
        )


def _glyph_lines(page: pymupdf.Page) -> list[list[_Glyph]]:
    text_blocks = (
        block for block in page.get_text("rawdict")["blocks"] if block["type"] == 0
    )
    return [
        [
            _Glyph(
                char=char["c"],
                bbox=pymupdf.Rect(char["bbox"]),
                origin=pymupdf.Point(char["origin"]),
                direction=pymupdf.Point(line["dir"]),
                font_size=span["size"],
                color=span["color"],
            )
            for span in line["spans"]
            for char in span["chars"]
        ]
        for block in text_blocks
        for line in block["lines"]
    ]


def _page_text(glyph_lines: list[list[_Glyph]]) -> tuple[str, list[_Glyph | None]]:
    """Join the page's text lines with newlines; None marks each line break."""
    glyph_at: list[_Glyph | None] = []
    for line in glyph_lines:
        glyph_at.extend(line)
        glyph_at.append(None)
    text = "".join("\n" if glyph is None else glyph.char for glyph in glyph_at)
    return text, glyph_at


def _replacements(
    finding: Finding, glyph_at: list[_Glyph | None], replace: Replacer
) -> list[_Replacement]:
    """One replacement per text line the finding covers."""
    fake_chars = iter(char for char in replace(finding.value) if char.isalnum())
    segments: list[list[tuple[_Glyph, str]]] = [[]]
    for glyph in glyph_at[finding.start : finding.end]:
        if glyph is None:
            segments.append([])
        else:
            # Letters and digits take the next fake character; "-", spaces etc. stay.
            new_char = next(fake_chars) if glyph.char.isalnum() else glyph.char
            segments[-1].append((glyph, new_char))
    return [_replacement_for(segment) for segment in segments if segment]


def _replacement_for(segment: list[tuple[_Glyph, str]]) -> _Replacement:
    glyphs = [glyph for glyph, _ in segment]
    first = glyphs[0]
    return _Replacement(
        redaction_area=_union(_cap_height_band(glyph) for glyph in glyphs),
        available_length=_length_along(
            _union(glyph.bbox for glyph in glyphs), first.direction
        ),
        origin=first.origin,
        rotation=_rotation(first.direction),
        font_size=first.font_size,
        color=first.color,
        text="".join(new_char for _, new_char in segment),
    )


def _cap_height_band(glyph: _Glyph) -> pymupdf.Rect:
    """Narrow the glyph box, across the line direction, to baseline..cap height."""
    up = pymupdf.Point(glyph.direction.y, -glyph.direction.x)
    cap_top = glyph.origin + up * (CAP_HEIGHT_PER_FONT_SIZE * glyph.font_size)
    band = pymupdf.Rect(glyph.bbox)
    if abs(up.y) >= abs(up.x):
        band.y0, band.y1 = sorted((glyph.origin.y, cap_top.y))
    else:
        band.x0, band.x1 = sorted((glyph.origin.x, cap_top.x))
    return band


def _union(rects) -> pymupdf.Rect:
    rects = iter(rects)
    union = pymupdf.Rect(next(rects))
    for rect in rects:
        union |= rect
    return union


def _length_along(area: pymupdf.Rect, direction: pymupdf.Point) -> float:
    return abs(direction.x) * area.width + abs(direction.y) * area.height


def _rotation(direction: pymupdf.Point) -> int:
    """insert_text only rotates in quarter turns; page y points down."""
    degrees = math.degrees(math.atan2(-direction.y, direction.x))
    return round(degrees / 90) * 90 % 360


def _fitting_font_size(replacement: _Replacement) -> float:
    """Shrink the replacement font when it is longer than the text it replaces."""
    length = pymupdf.get_text_length(
        replacement.text, fontname=REPLACEMENT_FONT, fontsize=replacement.font_size
    )
    if length <= replacement.available_length:
        return replacement.font_size
    return replacement.font_size * replacement.available_length / length
