"""Extractors: source-specific readers that produce a single AnnotatedLazyFrame.

An `Extractor` is the `extractor` of a `LeafETL` (see `j6p.etl`). Extractors
are specific to their *source*, not merely the file format, so they are grouped
by source below.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import polars as pl
import pymupdf

from j6p.datatypes import AnnotatedLazyFrame, Extractor

# ---- Schwab ----


def schwab_json_reader(
    path: str | Path, *, key_containing_records: str | None = None
) -> Extractor:
    """Return a reader for a Schwab banking/investment transaction JSON file.

    Schwab transaction exports are a JSON object with the records nested under
    a key (e.g. "BrokerageTransactions" for investment, "PostedTransactions"
    for banking).

    Args:
        path: Path to the Schwab JSON file.
        key_containing_records: The key whose value is the list of transaction
            records. When None, the file must be a bare JSON array.
    """
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        if key_containing_records is None:
            lazy_frame = pl.read_json(p).lazy()
        else:
            with open(p) as f:
                data = json.load(f)
            lazy_frame = pl.DataFrame(data[key_containing_records]).lazy()

        annotations = {"source_path": p}
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor


_SCHWAB_BANKING_JSON_COLUMN_ORDER = [
    "CheckNumber",
    "Description",
    "Date",
    "RunningBalance",
    "Withdrawal",
    "Deposit",
    "Type",
]


def schwab_banking_csv_reader(path: str | Path) -> Extractor:
    """Return a Schwab banking CSV reader shaped like the PostedTransactions JSON."""
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        lazy_frame = (
            pl.read_csv(p, infer_schema=False)
            .lazy()
            .filter(pl.col("Status") == "Posted")
            .with_columns(
                pl.when(pl.col("CheckNumber") != "").then(pl.col("CheckNumber"))
            )
            .select(_SCHWAB_BANKING_JSON_COLUMN_ORDER)
        )

        annotations = {"source_path": p}
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor


_SCHWAB_BANKING_STATEMENT_COLUMN_ORDER = [
    "Date Posted",
    "Description",
    "Details",
    "Debits",
    "Credits",
    "Balance",
]


def schwab_banking_statement_pdf_reader(path: str | Path) -> Extractor:
    """Return a reader for the Activity table of a Schwab banking statement PDF."""
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        with pymupdf.open(p) as document:
            lines_per_page = [_schwab_lines_in_reading_order(page) for page in document]
        document_text = "\n".join(
            _text_of(line) for lines in lines_per_page for line in lines
        )

        activity_rows = _schwab_activity_rows(lines_per_page)
        activity_records = [_schwab_activity_record(row) for row in activity_rows]
        lazy_frame = pl.LazyFrame(
            activity_records,
            schema={name: pl.String for name in _SCHWAB_BANKING_STATEMENT_COLUMN_ORDER},
        )

        annotations = {
            "source_path": p,
            "account_number": _schwab_account_number(document_text),
            "statement_period": _schwab_statement_period(document_text),
        }
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor


_SCHWAB_MONTH = (
    r"(?:January|February|March|April|May|June|July"
    r"|August|September|October|November|December)"
)
_SCHWAB_STATEMENT_PERIOD = re.compile(
    rf"(?P<first_day>{_SCHWAB_MONTH} \d{{1,2}}(?:-\d{{1,2}})?, \d{{4}})"
    rf"(?: to\n?[^\n]*?(?P<last_day>{_SCHWAB_MONTH} \d{{1,2}}, \d{{4}}))?"
)
_SCHWAB_ACCOUNT_NUMBER = re.compile(r"(?<=Account Number: )\d+")
_SCHWAB_POSTING_DATE = re.compile(r"\d{2}/\d{2}")
_SCHWAB_AMOUNT = re.compile(r"\(?\$?[\d,]+\.\d{2}\)?")
_SCHWAB_PAGE_FOOTER = re.compile(r"^(?:Page \d+ of \d+|©)")
_SCHWAB_ACTIVITY_HEADER_WORDS = {"Description", "Debits", "Credits", "Balance"}
_SCHWAB_AMOUNT_COLUMNS = ["Debits", "Credits", "Balance"]
_SCHWAB_ENDING_BALANCE = "Ending Balance"


class _Word(NamedTuple):
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


_Line = list[_Word]


@dataclass
class _SchwabActivityRow:
    date_posted: str
    description: str
    amounts_by_column: dict[str, str]
    detail_lines: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _SchwabAmountColumns:
    left_edge: float
    right_edge_by_name: dict[str, float]


def _schwab_lines_in_reading_order(page: pymupdf.Page) -> list[_Line]:
    """NOTE: groups words by baseline instead of trusting the order the PDF
    draws them in, which an obfuscated PDF changes."""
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


def _schwab_activity_rows(
    lines_per_page: list[list[_Line]],
) -> list[_SchwabActivityRow]:
    """NOTE: the table restarts under the header on every continued page, and
    ends after the Ending Balance row."""
    rows: list[_SchwabActivityRow] = []
    for lines in lines_per_page:
        amount_columns = None
        for line in lines:
            if amount_columns is None:
                amount_columns = _schwab_amount_columns_if_header(line)
                continue
            if _SCHWAB_PAGE_FOOTER.match(_text_of(line)):
                break
            if row := _schwab_activity_row_if_starts_row(line, amount_columns):
                rows.append(row)
                if row.description == _SCHWAB_ENDING_BALANCE:
                    return rows
            elif rows:
                rows[-1].detail_lines.append(_text_of(line))
    return rows


def _schwab_amount_columns_if_header(line: _Line) -> _SchwabAmountColumns | None:
    words_by_text = {word.text: word for word in line}
    if not _SCHWAB_ACTIVITY_HEADER_WORDS <= words_by_text.keys():
        return None
    return _SchwabAmountColumns(
        left_edge=words_by_text["Debits"].x0,
        right_edge_by_name={
            name: words_by_text[name].x1 for name in _SCHWAB_AMOUNT_COLUMNS
        },
    )


def _schwab_activity_row_if_starts_row(
    line: _Line, amount_columns: _SchwabAmountColumns
) -> _SchwabActivityRow | None:
    amounts = [word for word in line if _is_in_amount_columns(word, amount_columns)]
    text_words = [word for word in line if word not in amounts]
    if not text_words or not _SCHWAB_POSTING_DATE.fullmatch(text_words[0].text):
        return None
    return _SchwabActivityRow(
        date_posted=text_words[0].text,
        description=_text_of(text_words[1:]),
        amounts_by_column={
            _nearest_amount_column(word, amount_columns): word.text for word in amounts
        },
    )


def _is_in_amount_columns(word: _Word, amount_columns: _SchwabAmountColumns) -> bool:
    """NOTE: a dollar figure inside a description ends before the Debits column
    starts, so it stays part of the text."""
    return (
        _SCHWAB_AMOUNT.fullmatch(word.text) is not None
        and word.x1 > amount_columns.left_edge
    )


def _nearest_amount_column(word: _Word, amount_columns: _SchwabAmountColumns) -> str:
    """NOTE: amounts are right-aligned under their column's header."""
    return min(
        amount_columns.right_edge_by_name,
        key=lambda name: abs(amount_columns.right_edge_by_name[name] - word.x1),
    )


def _schwab_activity_record(row: _SchwabActivityRow) -> dict[str, str | None]:
    return {
        "Date Posted": row.date_posted,
        "Description": row.description,
        "Details": " ".join(row.detail_lines) or None,
        "Debits": row.amounts_by_column.get("Debits"),
        "Credits": row.amounts_by_column.get("Credits"),
        "Balance": row.amounts_by_column.get("Balance"),
    }


def _schwab_account_number(document_text: str) -> str:
    return _first_schwab_match(document_text, _SCHWAB_ACCOUNT_NUMBER)[0]


def _schwab_statement_period(document_text: str) -> str:
    """NOTE: a period spanning two months wraps onto the next line, after the
    name and account number printed to its left."""
    match = _first_schwab_match(document_text, _SCHWAB_STATEMENT_PERIOD)
    if match["last_day"] is None:
        return match["first_day"]
    return f"{match['first_day']} to {match['last_day']}"


def _first_schwab_match(text: str, pattern: re.Pattern) -> re.Match:
    if match := pattern.search(text):
        return match
    raise ValueError(f"No text matching {pattern.pattern!r}")


def _text_of(words: list[_Word]) -> str:
    return " ".join(word.text for word in words)


def schwab_xml_reader(path: str | Path) -> Extractor:
    """Return a reader for a Schwab OFX/XML 1099 file.

    Not yet implemented — polars has no native XML scan. Parsing via stdlib xml
    will be added when 1099 ingestion is built out.
    """
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        raise NotImplementedError(f"schwab_xml_reader not yet implemented for {p}")

    return extractor


# ---- Wise ----


def wise_csv_reader(path: str | Path) -> Extractor:
    """Return a reader for a Wise transaction-history CSV file.

    The Wise export is a single flat CSV whose header row names the columns.
    All values are read as strings (no type inference) so the data stays
    exactly as exported. Empty fields become null.

    Args:
        path: Path to the Wise CSV file.
    """
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        lazy_frame = pl.read_csv(p, infer_schema=False).lazy()

        annotations = {"source_path": p}
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor


# ---- ING DE ----


_ING_DE_HEADER_PREFIX = "Buchung;"


def ing_de_csv_reader(path: str | Path) -> Extractor:
    """Return a reader for an ING Germany (ING-DiBa) Umsatzanzeige CSV file.

    The export is a semicolon-separated, ISO-8859 CSV whose header row follows
    a preamble of varying length.

    Args:
        path: Path to the ING CSV file.
    """
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        lazy_frame = pl.read_csv(
            p,
            separator=";",
            infer_schema=False,
            skip_rows=_count_lines_before_ing_de_header(p),
            encoding="latin-1",
        ).lazy()

        annotations = {"source_path": p}
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor


def _count_lines_before_ing_de_header(path: Path) -> int:
    with open(path, encoding="latin-1") as f:
        for line_index, line in enumerate(f):
            if line.startswith(_ING_DE_HEADER_PREFIX):
                return line_index
    raise ValueError(f"No ING header row starting with {_ING_DE_HEADER_PREFIX!r}")


# ---- Citi ----


def citi_banking_csv_reader(path: str | Path) -> Extractor:
    """Return a reader for a Citi banking (checking) transaction CSV file.

    Every data row ends with a trailing comma that the header lacks, so the
    resulting empty extra field is truncated.

    Args:
        path: Path to the Citi CSV file.
    """
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        lazy_frame = pl.read_csv(
            p, infer_schema=False, truncate_ragged_lines=True
        ).lazy()

        annotations = {"source_path": p}
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor


# ---- Known balances ----


def known_balances_csv_reader(path: str | Path) -> Extractor:
    """Return a reader for a known-balances CSV (see templates/known_balances.csv)."""
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        lazy_frame = pl.scan_csv(p, infer_schema=False, comment_prefix="#")

        annotations = {"source_path": p}
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor


# ---- Internal counterparties ----


def internal_counterparties_txt_reader(path: str | Path) -> Extractor:
    """Return a reader for an internal-counterparties TXT file (see templates/)."""
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        with open(p, encoding="utf-8") as f:
            lines = f.read().splitlines()
        names = [line for line in lines if not line.startswith("#")]
        lazy_frame = pl.LazyFrame(
            {"Counterparty": names}, schema={"Counterparty": pl.String}
        )

        annotations = {"source_path": p}
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor


# ---- Generic ----


def xls_reader(path: str | Path, **kwargs) -> Extractor:
    """Return a reader for an Excel file (.xls / .xlsx).

    Requires an Excel engine (fastexcel or xlsx2csv for .xlsx; xlrd for .xls).
    Install via: uv add fastexcel   or   uv add xlrd
    """
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        lazy_frame = pl.read_excel(p, **kwargs).lazy()

        annotations = {"source_path": p}
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor


def parquet_reader(path: str | Path) -> Extractor:
    """Return a reader for a previously-written Parquet file."""
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        lazy_frame = pl.scan_parquet(p)

        annotations = {"source_path": p}
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor
