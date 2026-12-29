import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import NamedTuple

import polars as pl
import pymupdf

from j6p.data_pipeline import AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Extractor
from j6p.data_pipeline.validation import InvalidDataError

# --- Statement: a table of transactions, one row per date ---


@dataclass(frozen=True)
class TableLayout:
    amount_columns: list[str]  # as written in the header
    date: re.Pattern
    end_of_table: re.Pattern
    end_of_page: re.Pattern | None = None
    ignored_lines: re.Pattern | None = None
    description_column: str = "Description"
    # Negative: -1.00, (1.00) or 1.00-
    amount: re.Pattern = re.compile(r"\(?-?\$?[\d,]+\.\d{2}[)-]?")


def build_pdf_statement_reader(
    path: Path,
    layout: TableLayout,
    *,
    find_annotations: Callable[[str], dict[str, str]],
) -> Extractor:
    def extractor() -> AnnotatedLazyFrame:
        with pymupdf.open(path) as document:
            lines_per_page = [_group_words_into_lines(page) for page in document]
        rows = _find_table_rows(lines_per_page, layout)
        if not rows:
            raise InvalidDataError(
                f"[{path.name}] no rows below the headers "
                f"{layout.description_column}, {', '.join(layout.amount_columns)}"
            )
        document_text = "\n".join(
            _join_words(line) for lines in lines_per_page for line in lines
        )
        return AnnotatedLazyFrame(
            lazy_frame=pl.LazyFrame(
                [_convert_row_to_record(row) for row in rows],
                schema=dict.fromkeys(
                    ["Date", "Description", "Details", *layout.amount_columns],
                    pl.String,
                ),
            ),
            annotations={"source_path": path, **find_annotations(document_text)},
        )

    return extractor


def find_first_match(text: str, pattern: re.Pattern) -> re.Match:
    if match := pattern.search(text):
        return match
    raise ValueError(f"No text matching {pattern.pattern!r}")


def add_year_from_statement_period(
    lazy_frame: pl.LazyFrame, column: str, *, last_day: date
) -> pl.LazyFrame:
    month_and_day = pl.col(column).str.slice(0, 5)
    month = month_and_day.str.slice(0, 2).cast(pl.Int8)
    # A December-to-January statement covers two years.
    is_in_previous_year = month > last_day.month
    year = last_day.year - is_in_previous_year.cast(pl.Int32)
    return lazy_frame.with_columns(
        pl.concat_str(month_and_day, year, separator="/").alias(column)
    )


# --- Lines: words that share a baseline ---


class _Word(NamedTuple):
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


_Line = list[_Word]


def _group_words_into_lines(page: pymupdf.Page) -> list[_Line]:
    # Words can be stored in any order in a PDF, and sideways, so lines are rebuilt
    # from positions.
    rotation = page.rotation_matrix  # slow, so only once per page
    words = sorted(
        (
            _Word(*(pymupdf.Rect(word[:4]) * rotation), word[4])
            for word in page.get_text("words")
        ),
        key=lambda word: (word.y1, word.x0),
    )
    lines: list[_Line] = []
    for word in words:
        if lines and _share_baseline(lines[-1][0], word):
            lines[-1].append(word)
        else:
            lines.append([word])
    return [sorted(line, key=lambda word: word.x0) for line in lines]


def _share_baseline(word: _Word, other_word: _Word) -> bool:
    half_word_height = (word.y1 - word.y0) / 2
    return abs(word.y1 - other_word.y1) < half_word_height


def _join_words(words: list[_Word]) -> str:
    return " ".join(word.text for word in words)


# --- Rows: lines below the header, amounts assigned to the nearest column ---


@dataclass
class _Row:
    date: str
    description: str
    amounts_by_column: dict[str, str]
    detail_lines: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _AmountColumns:
    left_edge: float
    right_edge_by_name: dict[str, float]


def _find_table_rows(
    lines_per_page: list[list[_Line]], layout: TableLayout
) -> list[_Row]:
    rows: list[_Row] = []
    for lines in lines_per_page:
        amount_columns = None
        for line in lines:
            if amount_columns is None:
                amount_columns = _find_amount_columns_if_header(line, layout)
                continue
            text = _join_words(line)
            if layout.end_of_table.match(text):
                return rows
            if layout.end_of_page and layout.end_of_page.match(text):
                break
            if layout.ignored_lines and layout.ignored_lines.match(text):
                continue
            if row := _parse_row_if_starts_with_date(line, amount_columns, layout):
                rows.append(row)
            elif rows:
                rows[-1].detail_lines.append(text)
    if rows:
        # Rows on a page without headers would be missing.
        raise InvalidDataError(
            f"no end of the table: no line like {layout.end_of_table.pattern!r}"
        )
    return rows


def _find_amount_columns_if_header(
    line: _Line, layout: TableLayout
) -> _AmountColumns | None:
    headers = [_find_words(line, name) for name in layout.amount_columns]
    if not _find_words(line, layout.description_column) or not all(headers):
        return None
    return _AmountColumns(
        left_edge=min(words[0].x0 for words in headers),
        right_edge_by_name={
            name: words[-1].x1
            for name, words in zip(layout.amount_columns, headers, strict=True)
        },
    )


def _find_words(line: _Line, text: str) -> list[_Word]:
    length = len(text.split())
    for start in range(len(line)):
        words = line[start : start + length]
        if _join_words(words) == text:
            return words
    return []


def _parse_row_if_starts_with_date(
    line: _Line, amount_columns: _AmountColumns, layout: TableLayout
) -> _Row | None:
    amounts = [
        word
        for word in line
        if layout.amount.fullmatch(word.text) and word.x1 > amount_columns.left_edge
    ]
    text_words = [word for word in line if word not in amounts]
    if not (amounts and text_words and layout.date.fullmatch(text_words[0].text)):
        return None
    return _Row(
        date=text_words[0].text,
        description=_join_words(text_words[1:]),
        amounts_by_column={
            _find_nearest_column(word, amount_columns): word.text for word in amounts
        },
    )


def _find_nearest_column(word: _Word, amount_columns: _AmountColumns) -> str:
    return min(
        amount_columns.right_edge_by_name,
        key=lambda name: abs(amount_columns.right_edge_by_name[name] - word.x1),
    )


def _convert_row_to_record(row: _Row) -> dict[str, str | None]:
    return {
        "Date": row.date,
        "Description": row.description,
        "Details": " ".join(row.detail_lines) or None,
        **row.amounts_by_column,
    }
