import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import polars as pl
import pymupdf

from j6p.data_pipeline import AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Extractor

_STATEMENT_COLUMN_ORDER = [
    "Date Posted",
    "Description",
    "Details",
    "Debits",
    "Credits",
    "Balance",
]


def build_schwab_banking_statement_pdf_reader(path: Path) -> Extractor:
    def extractor() -> AnnotatedLazyFrame:
        with pymupdf.open(path) as document:
            lines_per_page = [_group_words_into_lines(page) for page in document]
        document_text = "\n".join(
            _join_words(line) for lines in lines_per_page for line in lines
        )

        activity_rows = _find_activity_rows(lines_per_page)
        activity_records = [
            _convert_activity_row_to_record(row) for row in activity_rows
        ]
        lazy_frame = pl.LazyFrame(
            activity_records,
            schema={name: pl.String for name in _STATEMENT_COLUMN_ORDER},
        )

        annotations = {
            "source_path": path,
            "account_number": _find_account_number(document_text),
            "statement_period": _find_statement_period(document_text),
        }
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor


_MONTH = (
    r"(?:January|February|March|April|May|June|July"
    r"|August|September|October|November|December)"
)
_STATEMENT_PERIOD = re.compile(
    rf"(?P<first_day>{_MONTH} \d{{1,2}}(?:-\d{{1,2}})?, \d{{4}})"
    rf"(?: to\n?[^\n]*?(?P<last_day>{_MONTH} \d{{1,2}}, \d{{4}}))?"
)
_ACCOUNT_NUMBER = re.compile(r"(?<=Account Number: )\d+")
_POSTING_DATE = re.compile(r"\d{2}/\d{2}")
_AMOUNT = re.compile(r"\(?\$?[\d,]+\.\d{2}\)?")
_PAGE_FOOTER = re.compile(r"^(?:Page \d+ of \d+|©)")
_ACTIVITY_HEADER_WORDS = {"Description", "Debits", "Credits", "Balance"}
_AMOUNT_COLUMNS = ["Debits", "Credits", "Balance"]
_ENDING_BALANCE = "Ending Balance"


class _Word(NamedTuple):
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


_Line = list[_Word]


@dataclass
class _ActivityRow:
    date_posted: str
    description: str
    amounts_by_column: dict[str, str]
    detail_lines: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _AmountColumns:
    left_edge: float
    right_edge_by_name: dict[str, float]


def _group_words_into_lines(page: pymupdf.Page) -> list[_Line]:
    # Words can be stored in any order in a PDF, so lines are rebuilt from positions.
    words = sorted(
        (_Word(*word[:5]) for word in page.get_text("words")),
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


def _find_activity_rows(
    lines_per_page: list[list[_Line]],
) -> list[_ActivityRow]:
    rows: list[_ActivityRow] = []
    for lines in lines_per_page:
        amount_columns = None
        for line in lines:
            if amount_columns is None:
                amount_columns = _find_amount_columns_if_header(line)
                continue
            if _PAGE_FOOTER.match(_join_words(line)):
                break
            if row := _parse_activity_row_if_starts_row(line, amount_columns):
                rows.append(row)
                if row.description == _ENDING_BALANCE:
                    return rows
            elif rows:
                rows[-1].detail_lines.append(_join_words(line))
    return rows


def _find_amount_columns_if_header(line: _Line) -> _AmountColumns | None:
    words_by_text = {word.text: word for word in line}
    if not _ACTIVITY_HEADER_WORDS <= words_by_text.keys():
        return None
    return _AmountColumns(
        left_edge=words_by_text["Debits"].x0,
        right_edge_by_name={name: words_by_text[name].x1 for name in _AMOUNT_COLUMNS},
    )


def _parse_activity_row_if_starts_row(
    line: _Line, amount_columns: _AmountColumns
) -> _ActivityRow | None:
    amounts = [word for word in line if _is_in_amount_columns(word, amount_columns)]
    text_words = [word for word in line if word not in amounts]
    if not text_words or not _POSTING_DATE.fullmatch(text_words[0].text):
        return None
    return _ActivityRow(
        date_posted=text_words[0].text,
        description=_join_words(text_words[1:]),
        amounts_by_column={
            _find_nearest_amount_column(word, amount_columns): word.text
            for word in amounts
        },
    )


def _is_in_amount_columns(word: _Word, amount_columns: _AmountColumns) -> bool:
    return (
        _AMOUNT.fullmatch(word.text) is not None and word.x1 > amount_columns.left_edge
    )


def _find_nearest_amount_column(word: _Word, amount_columns: _AmountColumns) -> str:
    return min(
        amount_columns.right_edge_by_name,
        key=lambda name: abs(amount_columns.right_edge_by_name[name] - word.x1),
    )


def _convert_activity_row_to_record(row: _ActivityRow) -> dict[str, str | None]:
    return {
        "Date Posted": row.date_posted,
        "Description": row.description,
        "Details": " ".join(row.detail_lines) or None,
        "Debits": row.amounts_by_column.get("Debits"),
        "Credits": row.amounts_by_column.get("Credits"),
        "Balance": row.amounts_by_column.get("Balance"),
    }


def _find_account_number(document_text: str) -> str:
    return _find_first_match(document_text, _ACCOUNT_NUMBER)[0]


def _find_statement_period(document_text: str) -> str:
    # A period spanning two months wraps onto the next line of the PDF.
    match = _find_first_match(document_text, _STATEMENT_PERIOD)
    if match["last_day"] is None:
        return match["first_day"]
    return f"{match['first_day']} to {match['last_day']}"


def _find_first_match(text: str, pattern: re.Pattern) -> re.Match:
    if match := pattern.search(text):
        return match
    raise ValueError(f"No text matching {pattern.pattern!r}")


def _join_words(words: list[_Word]) -> str:
    return " ".join(word.text for word in words)
