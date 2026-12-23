import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import NamedTuple

import polars as pl
import pymupdf

from j6p.common_transformations import (
    build_duplicate_transactions_merger,
    convert_string_to_unsigned_integer,
    convert_usd_string_to_decimal,
    localize_dates_in_timezone,
    number_entries_within_day,
    number_repeated_rows,
    rename_columns,
    reorder_columns,
)
from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Extractor, Loader
from j6p.data_pipeline.extractors import csv_reader, json_reader
from j6p.data_pipeline.loaders import return_only
from j6p.normalized_bank import (
    TransactionType,
    build_normalized_bank_etl,
    select_normalized_columns,
    translate_bank_type,
)
from j6p.validation import (
    InvalidDataError,
    stop_if_columns_changed,
    validate,
    warn_about_unused_files,
)

# --- Checking: normalized ---


def build_normalized_schwab_checking_etl(
    schwab_checking: ETL,
    *,
    known_balances: ETL,
    internal_counterparties: Extractor,
    loader: Loader,
) -> ETL:
    return build_normalized_bank_etl(
        {"transactions_from_all_files": schwab_checking},
        normalizer=_normalize_schwab_checking,
        known_balances=known_balances,
        internal_counterparties=internal_counterparties,
        loader=loader,
    )


_TYPES = {
    "ACH": TransactionType.BANK_TRANSFER,
    "ATM": TransactionType.CASH_WITHDRAWAL,
    "CREDIT": TransactionType.BANK_TRANSFER,
    "DEBIT": TransactionType.BANK_TRANSFER,
    "INTADJUST": TransactionType.INTEREST,
    "TRANSFER": TransactionType.BANK_TRANSFER,
    "VISA": TransactionType.CARD_PAYMENT,
}


def _normalize_schwab_checking(
    transactions_from_all_files: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    description_with_statement_text = pl.concat_str(
        "Description",
        "Statement Description",
        "Statement Details",
        separator=" ",
        ignore_nulls=True,
    )
    # Statements don't state a type.
    has_statement_text = pl.col("Statement Description").is_not_null()
    normalized_transactions = select_normalized_columns(
        transactions_from_all_files.lazy_frame,
        posting_date=pl.col("Posting Date"),
        institution=pl.lit("Schwab"),
        account=pl.col("Account"),
        currency=pl.lit("USD"),
        amount=pl.col("Deposit (USD)").fill_null(0)
        - pl.col("Withdrawal (USD)").fill_null(0),
        fee=pl.lit(None),
        bank_balance=pl.col("Balance (USD)"),
        transaction_type=translate_bank_type(
            pl.col("Type"), _TYPES, source="Schwab", may_be_blank=has_statement_text
        ),
        bank_type=pl.col("Type"),
        counterparty=description_with_statement_text,
        description=pl.coalesce("Description", "Statement Description"),
    )
    return AnnotatedLazyFrame(
        lazy_frame=normalized_transactions,
        annotations=transactions_from_all_files.annotations,
    )


# --- Checking: all files combined ---


_COLUMNS_IDENTIFYING_A_TRANSACTION = [
    "Account",
    "Posting Date",
    "Withdrawal (USD)",
    "Deposit (USD)",
    "Balance (USD)",
]
_CHECKING_SCHEMA = pl.Schema(
    {
        "Posting Date": pl.Datetime(time_zone="America/New_York"),
        "Account": pl.String,
        "Check Number": pl.UInt32,
        "Description": pl.String,
        "Balance (USD)": pl.Decimal(18, 2),
        "Withdrawal (USD)": pl.Decimal(18, 2),
        "Deposit (USD)": pl.Decimal(18, 2),
        "Type": pl.String,
        "Statement Description": pl.String,
        "Statement Details": pl.String,
    }
)


def build_schwab_checking_etl(folder: Path, *, loader: Loader) -> ETL:
    json_paths = sorted(folder.glob("*.json", case_sensitive=False))
    csv_paths = sorted(folder.glob("*.csv", case_sensitive=False))
    statement_paths = sorted(folder.glob("*.pdf", case_sensitive=False))
    if not (json_paths or csv_paths or statement_paths):
        raise FileNotFoundError(f"No Schwab JSON, CSV or PDF files in {folder}")
    warn_about_unused_files(
        folder, used_paths=[*json_paths, *csv_paths, *statement_paths]
    )

    return ETL(
        extractors={
            **{
                path.name: build_schwab_banking_json_etl(path, loader=return_only())
                for path in json_paths
            },
            **{
                path.name: build_schwab_banking_csv_etl(path, loader=return_only())
                for path in csv_paths
            },
            **{
                path.name: ETL(
                    extractors={"statement": _build_schwab_banking_statement_etl(path)},
                    transformer=_reshape_statement_like_exports,
                    loader=return_only(),
                )
                for path in statement_paths
            },
        },
        transformer=build_duplicate_transactions_merger(
            schema=_CHECKING_SCHEMA,
            columns_to_match=_COLUMNS_IDENTIFYING_A_TRANSACTION,
            columns_to_sort_by=["Account", "Posting Date"],
            date_column="Posting Date",
        ),
        loader=loader,
    )


# --- Brokerage: all files combined ---


_BROKERAGE_SCHEMA = pl.Schema(
    {
        "Posting Date": pl.Datetime(time_zone="America/New_York"),
        "As Of Date": pl.Datetime(time_zone="America/New_York"),
        "Account": pl.String,
        "Action": pl.String,
        "Symbol": pl.String,
        "Description": pl.String,
        "Quantity": pl.Decimal(18, 4),
        "Price (USD)": pl.Decimal(18, 4),
        "Fees & Commissions (USD)": pl.Decimal(18, 4),
        "Amount (USD)": pl.Decimal(18, 4),
        "Accounting Rule Code": pl.UInt8,
    }
)


def build_schwab_brokerage_etl(folder: Path, *, loader: Loader) -> ETL:
    json_paths = sorted(folder.glob("*.json", case_sensitive=False))
    if not json_paths:
        raise FileNotFoundError(f"No Schwab brokerage JSON files in {folder}")
    warn_about_unused_files(folder, used_paths=json_paths)

    return ETL(
        extractors={
            path.name: build_schwab_brokerage_json_etl(path, loader=return_only())
            for path in json_paths
        },
        transformer=build_duplicate_transactions_merger(
            schema=_BROKERAGE_SCHEMA,
            columns_to_match=_BROKERAGE_SCHEMA.names(),
            columns_to_sort_by=["Account", "Posting Date"],
            date_column="Posting Date",
        ),
        loader=loader,
    )


# --- Checking: JSON and CSV exports ---


_CHECKING_JSON_KEYS = [
    "FromDate",
    "ToDate",
    "PendingTransactions",
    "PostedTransactions",
    "TotalPendingCheckAndOtherCredit",
]
_CHECKING_EXPORT_COLUMNS = [
    "Date",
    "Type",
    "CheckNumber",
    "Description",
    "Withdrawal",
    "Deposit",
    "RunningBalance",
]


def build_schwab_banking_json_etl(path: Path, *, loader: Loader) -> ETL:
    return ETL(
        extractors={"schwab_export": json_reader(path)},
        transformer=transform_schwab_banking_json,
        loader=loader,
    )


def transform_schwab_banking_json(
    schwab_export: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    posted_transactions = _extract_records_under_key(
        stop_if_columns_changed(
            schwab_export.lazy_frame, expected_columns=_CHECKING_JSON_KEYS
        ),
        key="PostedTransactions",
    )
    posted_transactions_with_known_columns = stop_if_columns_changed(
        posted_transactions, expected_columns=_CHECKING_EXPORT_COLUMNS
    )
    cleaned_transactions = _clean_posted_transactions(
        posted_transactions_with_known_columns,
        source_path=schwab_export.annotations["source_path"],
    )
    return AnnotatedLazyFrame(
        lazy_frame=cleaned_transactions, annotations=schwab_export.annotations
    )


def build_schwab_banking_csv_etl(path: Path, *, loader: Loader) -> ETL:
    return ETL(
        extractors={"schwab_export": csv_reader(path)},
        transformer=transform_schwab_banking_csv,
        loader=loader,
    )


def transform_schwab_banking_csv(
    schwab_export: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    status = validate(
        pl.col("Status"),
        is_problem=pl.col("Status").ne_missing("Posted"),
        message=f"[{schwab_export.annotations['source_path'].name}] unknown Status",
        category=InvalidDataError,
        details=["Status"],
    )
    posted_transactions = (
        stop_if_columns_changed(
            schwab_export.lazy_frame,
            expected_columns=["Status", *_CHECKING_EXPORT_COLUMNS],
        )
        .filter(status == "Posted")
        .drop("Status")
    )
    cleaned_transactions = _clean_posted_transactions(
        posted_transactions, source_path=schwab_export.annotations["source_path"]
    )
    return AnnotatedLazyFrame(
        lazy_frame=cleaned_transactions, annotations=schwab_export.annotations
    )


def _clean_posted_transactions(
    posted_transactions: pl.LazyFrame, source_path: Path
) -> pl.LazyFrame:
    lazy_frame_with_consistent_column_names = rename_columns(
        posted_transactions,
        old_to_new_column_names={
            "Date": "Posting Date",
            "RunningBalance": "Balance",
            "CheckNumber": "Check Number",
        },
    )
    lazy_frame_with_account = _add_new_schwab_account_column_from_filename(
        lazy_frame_with_consistent_column_names, source_path
    )
    lazy_frame_with_localized_dates = localize_dates_in_timezone(
        lazy_frame_with_account,
        columns=["Posting Date"],
        date_format="%m/%d/%Y",
        timezone="America/New_York",
    )
    lazy_frame_with_usd_str_to_decimal = convert_usd_string_to_decimal(
        lazy_frame_with_localized_dates,
        columns=["Balance", "Withdrawal", "Deposit"],
        total_digits=18,
        digits_after_decimal_point=2,
    )
    lazy_frame_with_integer_check_number = convert_string_to_unsigned_integer(
        lazy_frame_with_usd_str_to_decimal,
        columns=["Check Number"],
        integer_type=pl.UInt32,
    )
    lazy_frame_with_reordered_columns = reorder_columns(
        lazy_frame_with_integer_check_number,
        column_names_left_to_right=[
            "Posting Date",
            "Account",
            "Check Number",
            "Description",
            "Balance (USD)",
            "Withdrawal (USD)",
            "Deposit (USD)",
            "Type",
        ],
    )
    lazy_frame_with_positions = number_entries_within_day(
        lazy_frame_with_reordered_columns,
        date_column="Posting Date",
        newest_first=True,
    )
    return number_repeated_rows(
        lazy_frame_with_positions, columns_to_match=_COLUMNS_IDENTIFYING_A_TRANSACTION
    )


# --- Brokerage: JSON exports ---


_BROKERAGE_JSON_KEYS = [
    "FromDate",
    "ToDate",
    "TotalTransactionsAmount",
    "TotalFeesAndCommAmount",
    "BrokerageTransactions",
]
_BROKERAGE_EXPORT_COLUMNS = [
    "Date",
    "Action",
    "Symbol",
    "Description",
    "Quantity",
    "Price",
    "Fees & Comm",
    "Amount",
    "AcctgRuleCd",
]


def build_schwab_brokerage_json_etl(path: Path, *, loader: Loader) -> ETL:
    return ETL(
        extractors={"schwab_export": json_reader(path)},
        transformer=transform_schwab_brokerage_json,
        loader=loader,
    )


def transform_schwab_brokerage_json(
    schwab_export: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    brokerage_transactions = _extract_records_under_key(
        stop_if_columns_changed(
            schwab_export.lazy_frame, expected_columns=_BROKERAGE_JSON_KEYS
        ),
        key="BrokerageTransactions",
    )
    lazy_frame_with_spelled_out_column_names = rename_columns(
        stop_if_columns_changed(
            brokerage_transactions, expected_columns=_BROKERAGE_EXPORT_COLUMNS
        ),
        old_to_new_column_names={
            "Fees & Comm": "Fees & Commissions",
            "AcctgRuleCd": "Accounting Rule Code",
        },
    )
    lazy_frame_with_account = _add_new_schwab_account_column_from_filename(
        lazy_frame_with_spelled_out_column_names,
        source_path=schwab_export.annotations["source_path"],
    )
    lazy_frame_with_localized_dates = localize_dates_in_timezone(
        _split_date_into_posted_and_as_of(lazy_frame_with_account),
        columns=["Posting Date", "As Of Date"],
        date_format="%m/%d/%Y",
        timezone="America/New_York",
    )
    lazy_frame_with_usd_str_to_decimal = convert_usd_string_to_decimal(
        lazy_frame_with_localized_dates,
        columns=["Price", "Fees & Commissions", "Amount"],
        total_digits=18,
        digits_after_decimal_point=4,
    )
    lazy_frame_with_numbers = lazy_frame_with_usd_str_to_decimal.with_columns(
        pl.col("Quantity")
        .str.replace_all(",", "", literal=True)
        .replace("", None)
        .cast(_BROKERAGE_SCHEMA["Quantity"]),
        pl.col("Accounting Rule Code")
        .replace("", None)
        .cast(_BROKERAGE_SCHEMA["Accounting Rule Code"]),
    )
    lazy_frame_with_positions = number_entries_within_day(
        reorder_columns(
            lazy_frame_with_numbers,
            column_names_left_to_right=_BROKERAGE_SCHEMA.names(),
        ),
        date_column="Posting Date",
        newest_first=True,
    )
    return AnnotatedLazyFrame(
        lazy_frame=number_repeated_rows(
            lazy_frame_with_positions, columns_to_match=_BROKERAGE_SCHEMA.names()
        ),
        annotations=schwab_export.annotations,
    )


def _split_date_into_posted_and_as_of(lazy_frame: pl.LazyFrame) -> pl.LazyFrame:
    date_parts = pl.col("Date").str.split_exact(" as of ", 1)
    posting_date = date_parts.struct.field("field_0")
    as_of_date = date_parts.struct.field("field_1").fill_null(posting_date)
    return lazy_frame.with_columns(
        posting_date.alias("Posting Date"), as_of_date.alias("As Of Date")
    ).drop("Date")


# --- Shared by checking and brokerage ---


def _extract_records_under_key(lazy_frame: pl.LazyFrame, key: str) -> pl.LazyFrame:
    return lazy_frame.select(pl.col(key).explode()).unnest(key)


def _add_new_schwab_account_column_from_filename(
    lazy_frame: pl.LazyFrame, source_path: Path
) -> pl.LazyFrame:
    account = re.match(r"(.*?XXX\d+)", source_path.name).group(1)
    lazy_frame_with_account = lazy_frame.with_columns(pl.lit(account).alias("Account"))
    return lazy_frame_with_account


# --- Checking: PDF statements: cleaned ---


def _reshape_statement_like_exports(
    statement: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    lazy_frame_with_transactions_only = statement.lazy_frame.filter(
        ~pl.col("Description").is_in(["Beginning Balance", "Ending Balance"])
    )
    lazy_frame_with_export_column_names = rename_columns(
        lazy_frame_with_transactions_only,
        old_to_new_column_names={
            "Date Posted": "Posting Date",
            "Description": "Statement Description",
            "Details": "Statement Details",
            "Debits (USD)": "Withdrawal (USD)",
            "Credits (USD)": "Deposit (USD)",
        },
    )
    lazy_frame_with_positions = number_entries_within_day(
        lazy_frame_with_export_column_names,
        date_column="Posting Date",
        newest_first=False,
    )
    lazy_frame_with_occurrences = number_repeated_rows(
        lazy_frame_with_positions, columns_to_match=_COLUMNS_IDENTIFYING_A_TRANSACTION
    )
    return AnnotatedLazyFrame(
        lazy_frame=lazy_frame_with_occurrences, annotations=statement.annotations
    )


def _build_schwab_banking_statement_etl(path: Path) -> ETL:
    return ETL(
        extractors={
            "schwab_statement": build_schwab_banking_statement_pdf_reader(path)
        },
        transformer=transform_schwab_banking_statement,
        loader=return_only(),
    )


def transform_schwab_banking_statement(
    schwab_statement: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    annotations = schwab_statement.annotations

    lazy_frame_with_years = _add_year_from_statement_period(
        schwab_statement.lazy_frame,
        column="Date Posted",
        statement_period=annotations["statement_period"],
    )
    lazy_frame_with_account = _add_new_schwab_account_column_from_account_number(
        lazy_frame_with_years, annotations["account_number"]
    )
    lazy_frame_with_localized_dates = localize_dates_in_timezone(
        lazy_frame_with_account,
        columns=["Date Posted"],
        date_format="%m/%d/%Y",
        timezone="America/New_York",
    )
    lazy_frame_with_usd_str_to_decimal = convert_usd_string_to_decimal(
        lazy_frame_with_localized_dates,
        columns=["Debits", "Credits", "Balance"],
        total_digits=18,
        digits_after_decimal_point=2,
    )
    lazy_frame_with_reordered_columns = reorder_columns(
        lazy_frame_with_usd_str_to_decimal,
        column_names_left_to_right=["Date Posted", "Account"],
    )
    transformed_annotated_lazy_frame = AnnotatedLazyFrame(
        lazy_frame=lazy_frame_with_reordered_columns,
        annotations=annotations,
    )
    return transformed_annotated_lazy_frame


def _add_year_from_statement_period(
    lazy_frame: pl.LazyFrame, column: str, statement_period: str
) -> pl.LazyFrame:
    first_day, last_day = _parse_first_and_last_day_of_statement_period(
        statement_period
    )
    month = pl.col(column).str.slice(0, 2).cast(pl.Int8)
    # A December-to-January statement covers two years.
    year = (
        pl.when(month <= last_day.month)
        .then(pl.lit(last_day.year))
        .otherwise(pl.lit(first_day.year))
    )
    date_with_year = pl.concat_str([pl.col(column), pl.lit("/"), year.cast(pl.String)])
    return lazy_frame.with_columns(date_with_year.alias(column))


def _parse_first_and_last_day_of_statement_period(
    statement_period: str,
) -> tuple[date, date]:
    if " to " in statement_period:
        first_day, last_day = statement_period.split(" to ")
        return _parse_month_day_year(first_day), _parse_month_day_year(last_day)
    month, first, last, year = re.fullmatch(
        r"(\w+) (\d+)-(\d+), (\d{4})", statement_period
    ).groups()
    return (
        _parse_month_day_year(f"{month} {first}, {year}"),
        _parse_month_day_year(f"{month} {last}, {year}"),
    )


def _parse_month_day_year(text: str) -> date:
    return datetime.strptime(text, "%B %d, %Y").date()


def _add_new_schwab_account_column_from_account_number(
    lazy_frame: pl.LazyFrame, account_number: str
) -> pl.LazyFrame:
    account = f"Schwab_Checking_XXX{account_number[-3:]}"
    lazy_frame_with_account = lazy_frame.with_columns(pl.lit(account).alias("Account"))
    return lazy_frame_with_account


# --- Checking: PDF statements: read from the page ---


_STATEMENT_COLUMN_ORDER = [
    "Date Posted",
    "Description",
    "Details",
    "Debits",
    "Credits",
    "Balance",
]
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


def build_schwab_banking_statement_pdf_reader(path: Path) -> Extractor:
    def extractor() -> AnnotatedLazyFrame:
        with pymupdf.open(path) as document:
            lines_per_page = [_group_words_into_lines(page) for page in document]
        document_text = "\n".join(
            _join_words(line) for lines in lines_per_page for line in lines
        )

        activity_rows = _find_activity_rows(lines_per_page)
        if not activity_rows:
            raise InvalidDataError(
                f"[{path.name}] no rows below the headers "
                f"{', '.join(sorted(_ACTIVITY_HEADER_WORDS))}"
            )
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


def _join_words(words: list[_Word]) -> str:
    return " ".join(word.text for word in words)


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


# --- 1099 tax forms ---


# TODO: read Schwab's 1099 tax forms (OFX/XML).
def build_schwab_1099_xml_reader(path: Path) -> Extractor:
    def extractor() -> AnnotatedLazyFrame:
        raise NotImplementedError(f"Reading Schwab 1099 forms is not supported: {path}")

    return extractor
