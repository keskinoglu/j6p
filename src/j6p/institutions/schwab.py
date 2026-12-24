import re
from datetime import date, datetime
from pathlib import Path

import polars as pl

from j6p.bank_normalization import (
    TransactionType,
    build_normalized_bank_etl,
    find_type_at_start,
    select_normalized_columns,
    translate_bank_type,
)
from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Extractor, Loader
from j6p.data_pipeline.extractors import csv_reader, json_reader
from j6p.data_pipeline.loaders import return_only
from j6p.data_pipeline.validation import (
    InvalidDataError,
    stop_if_columns_changed,
    validate,
    warn_about_unused_files,
)
from j6p.utils.common_transformations import (
    build_duplicate_transactions_merger,
    convert_string_to_unsigned_integer,
    convert_usd_string_to_decimal,
    localize_dates_in_timezone,
    number_entries_within_day,
    number_repeated_rows,
    rename_columns,
    reorder_columns,
)
from j6p.utils.pdf_statements import (
    TableLayout,
    build_pdf_statement_reader,
    find_first_match,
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
_STATEMENT_TYPES = {
    "ATM Withdrawal": TransactionType.CASH_WITHDRAWAL,
    "Check": TransactionType.BANK_TRANSFER,
    "Deposit Mobile Banking": TransactionType.DEPOSIT,
    "Electronic Deposit": TransactionType.BANK_TRANSFER,
    "Electronic Return Item": TransactionType.BANK_TRANSFER,
    "Electronic Withdrawal": TransactionType.BANK_TRANSFER,
    "Funds Transfer": TransactionType.BANK_TRANSFER,
    "Interest Paid": TransactionType.INTEREST,
    "Overdraft Transfer": TransactionType.BANK_TRANSFER,
    "P2P Zelle": TransactionType.BANK_TRANSFER,
    "Visa Debit Card Point of Sale": TransactionType.CARD_PAYMENT,
    "Visa Debit Card Purchase": TransactionType.CARD_PAYMENT,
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
    bank_type = pl.coalesce(
        "Type", find_type_at_start(pl.col("Statement Description"), _STATEMENT_TYPES)
    )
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
            bank_type, _TYPES | _STATEMENT_TYPES, source="Schwab"
        ),
        bank_type=bank_type,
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
        pl.col("Description") != "Beginning Balance"
    )
    lazy_frame_with_export_column_names = rename_columns(
        lazy_frame_with_transactions_only,
        old_to_new_column_names={
            "Date": "Posting Date",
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
        column="Date",
        statement_period=annotations["statement_period"],
    )
    lazy_frame_with_account = _add_new_schwab_account_column_from_account_number(
        lazy_frame_with_years, annotations["account_number"]
    )
    lazy_frame_with_localized_dates = localize_dates_in_timezone(
        lazy_frame_with_account,
        columns=["Date"],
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
        column_names_left_to_right=["Date", "Account"],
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


_STATEMENT_LAYOUT = TableLayout(
    amount_columns=["Debits", "Credits", "Balance"],
    date=re.compile(r"\d{2}/\d{2}"),
    end_of_table=re.compile(r"\d{2}/\d{2} Ending Balance"),
    end_of_page=re.compile(r"Page \d+ of \d+|©"),
)
_MONTH = (
    r"(?:January|February|March|April|May|June|July"
    r"|August|September|October|November|December)"
)
_STATEMENT_PERIOD = re.compile(
    rf"(?P<first_day>{_MONTH} \d{{1,2}}(?:-\d{{1,2}})?, \d{{4}})"
    rf"(?: to\n?[^\n]*?(?P<last_day>{_MONTH} \d{{1,2}}, \d{{4}}))?"
)
_ACCOUNT_NUMBER = re.compile(r"(?<=Account Number: )\d+")


def build_schwab_banking_statement_pdf_reader(path: Path) -> Extractor:
    return build_pdf_statement_reader(
        path, _STATEMENT_LAYOUT, find_annotations=_find_account_number_and_period
    )


def _find_account_number_and_period(document_text: str) -> dict[str, str]:
    return {
        "account_number": find_first_match(document_text, _ACCOUNT_NUMBER)[0],
        "statement_period": _find_statement_period(document_text),
    }


def _find_statement_period(document_text: str) -> str:
    # A period spanning two months wraps onto the next line of the PDF.
    match = find_first_match(document_text, _STATEMENT_PERIOD)
    if match["last_day"] is None:
        return match["first_day"]
    return f"{match['first_day']} to {match['last_day']}"


# --- 1099 tax forms ---


# TODO: read Schwab's 1099 tax forms (OFX/XML).
def build_schwab_1099_xml_reader(path: Path) -> Extractor:
    def extractor() -> AnnotatedLazyFrame:
        raise NotImplementedError(f"Reading Schwab 1099 forms is not supported: {path}")

    return extractor
