import re
from datetime import datetime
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
from j6p.data_pipeline.extractors import csv_reader
from j6p.data_pipeline.loaders import return_only
from j6p.data_pipeline.validation import (
    InvalidDataError,
    stop_if_columns_changed,
    validate,
    warn_about_unused_files,
)
from j6p.utils.common_transformations import (
    build_duplicate_transactions_merger,
    convert_usd_string_to_decimal,
    localize_dates_in_timezone,
    number_entries_within_day,
    number_repeated_rows,
    rename_columns,
)
from j6p.utils.pdf_statements import (
    TableLayout,
    add_year_from_statement_period,
    build_pdf_statement_reader,
    find_first_match,
)

# --- Checking: normalized ---


def build_normalized_citi_checking_etl(
    citi_checking: ETL,
    *,
    known_balances: ETL,
    internal_counterparties: Extractor,
    loader: Loader,
) -> ETL:
    return build_normalized_bank_etl(
        {"transactions_from_all_files": citi_checking},
        normalizer=_normalize_citi_checking,
        known_balances=known_balances,
        internal_counterparties=internal_counterparties,
        loader=loader,
    )


_TYPES = {
    "ACH Electronic Credit": TransactionType.BANK_TRANSFER,
    "ACH Electronic Debit": TransactionType.DIRECT_DEBIT,
    "Bill Payment": TransactionType.BANK_TRANSFER,
    "Cash Withdrawal": TransactionType.CASH_WITHDRAWAL,
    "Check": TransactionType.BANK_TRANSFER,
    "Citibank Global Transfer": TransactionType.BANK_TRANSFER,
    "Deposit": TransactionType.DEPOSIT,
    "Instant Payment Credit": TransactionType.BANK_TRANSFER,
    "Instant Payment Debit": TransactionType.BANK_TRANSFER,
    "Mobile Deposit": TransactionType.DEPOSIT,
    "Outgoing Intl Wire Transfer": TransactionType.BANK_TRANSFER,
    "Returned Insufficient Funds": TransactionType.BANK_TRANSFER,
    "Zelle Credit": TransactionType.BANK_TRANSFER,
    "Zelle Debit": TransactionType.BANK_TRANSFER,
}


def _normalize_citi_checking(
    transactions_from_all_files: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    description = pl.coalesce("Description", "Statement Description")
    # "PHONE COMPANY : ACH Electronic Debit" or "ACH Electronic Debit PHONE COMPANY"
    bank_type = find_type_at_start(
        pl.coalesce(description.str.extract(r" : (.*)$"), description), _TYPES
    )
    normalized_transactions = select_normalized_columns(
        transactions_from_all_files.lazy_frame,
        posting_date=pl.col("Posting Date"),
        institution=pl.lit("Citi"),
        account=pl.col("Account"),
        currency=pl.lit("USD"),
        # Citi already writes debits as negative amounts.
        amount=pl.col("Credit (USD)").fill_null(0) + pl.col("Debit (USD)").fill_null(0),
        fee=pl.lit(None),
        bank_balance=pl.col("Balance (USD)"),
        transaction_type=translate_bank_type(bank_type, _TYPES, source="Citi"),
        bank_type=bank_type,
        counterparty=description,
        description=description,
    )
    return AnnotatedLazyFrame(
        lazy_frame=normalized_transactions,
        annotations=transactions_from_all_files.annotations,
    )


# --- Checking: all files combined ---


_COLUMNS_IDENTIFYING_A_TRANSACTION = [
    "Account",
    "Posting Date",
    "Debit (USD)",
    "Credit (USD)",
]
_CHECKING_SCHEMA = pl.Schema(
    {
        "Posting Date": pl.Datetime(time_zone="America/New_York"),
        "Account": pl.String,
        "Description": pl.String,
        "Debit (USD)": pl.Decimal(18, 2),
        "Credit (USD)": pl.Decimal(18, 2),
        "Balance (USD)": pl.Decimal(18, 2),
        "Statement Description": pl.String,
    }
)


def build_citi_checking_etl(folder: Path, *, loader: Loader) -> ETL:
    csv_paths = sorted(folder.rglob("*.csv", case_sensitive=False))
    statement_paths = sorted(folder.rglob("*.pdf", case_sensitive=False))
    if not (csv_paths or statement_paths):
        raise FileNotFoundError(f"No Citi CSV or PDF files in {folder}")
    warn_about_unused_files(folder, used_paths=[*csv_paths, *statement_paths])

    return ETL(
        extractors={
            **{
                str(path.relative_to(folder)): _build_citi_checking_csv_etl(path)
                for path in csv_paths
            },
            **{
                str(path.relative_to(folder)): _build_citi_checking_statement_etl(path)
                for path in statement_paths
            },
        },
        transformer=build_duplicate_transactions_merger(
            schema=_CHECKING_SCHEMA,
            columns_to_match=_COLUMNS_IDENTIFYING_A_TRANSACTION,
            columns_to_sort_by=["Account", "Posting Date"],
            date_column="Posting Date",
            balance_column="Balance (USD)",
        ),
        loader=loader,
    )


# --- CSV exports ---


_EXPORT_COLUMNS = ["Status", "Date", "Description", "Debit", "Credit"]


def _build_citi_checking_csv_etl(path: Path) -> ETL:
    return ETL(
        # Citi ends every row except the header with an extra comma.
        extractors={"citi_export": csv_reader(path, truncate_ragged_lines=True)},
        transformer=_transform_citi_checking_csv,
        loader=return_only(),
    )


def _transform_citi_checking_csv(
    citi_export: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    status = validate(
        pl.col("Status"),
        is_problem=pl.col("Status").ne_missing("Cleared"),
        message=f"[{citi_export.annotations['source_path'].name}] unknown Status",
        category=InvalidDataError,
        details=["Status"],
    )
    cleared_transactions = (
        stop_if_columns_changed(
            citi_export.lazy_frame, expected_columns=_EXPORT_COLUMNS
        )
        .filter(status == "Cleared")
        .drop("Status")
    )
    lazy_frame_with_consistent_column_names = rename_columns(
        cleared_transactions, old_to_new_column_names={"Date": "Posting Date"}
    )
    lazy_frame_with_stripped_descriptions = (
        lazy_frame_with_consistent_column_names.with_columns(
            pl.col("Description").str.strip_chars()
        )
    )
    lazy_frame_with_account = _add_new_citi_account_column_from_filename(
        lazy_frame_with_stripped_descriptions,
        source_path=citi_export.annotations["source_path"],
    )
    lazy_frame_with_localized_dates = localize_dates_in_timezone(
        lazy_frame_with_account,
        columns=["Posting Date"],
        date_format="%m-%d-%Y",
        timezone="America/New_York",
    )
    lazy_frame_with_usd_str_to_decimal = convert_usd_string_to_decimal(
        lazy_frame_with_localized_dates,
        columns=["Debit", "Credit"],
        total_digits=18,
        digits_after_decimal_point=2,
    )
    lazy_frame_with_positions = number_entries_within_day(
        lazy_frame_with_usd_str_to_decimal,
        date_column="Posting Date",
        newest_first=True,
    )
    lazy_frame_with_occurrences = number_repeated_rows(
        lazy_frame_with_positions, columns_to_match=_COLUMNS_IDENTIFYING_A_TRANSACTION
    )
    return AnnotatedLazyFrame(
        lazy_frame=lazy_frame_with_occurrences, annotations=citi_export.annotations
    )


def _add_new_citi_account_column_from_filename(
    lazy_frame: pl.LazyFrame, source_path: Path
) -> pl.LazyFrame:
    account_digits = re.match(r"[A-Z]+_(\d+)_", source_path.name).group(1)
    return lazy_frame.with_columns(pl.lit(f"XXX{account_digits[-3:]}").alias("Account"))


# --- PDF statements ---


_STATEMENT_LAYOUT = TableLayout(
    amount_columns=["Amount Subtracted", "Amount Added", "Balance"],
    # Older statements have dates without a year.
    date=re.compile(r"\d{2}/\d{2}(?:/\d{2})?"),
    # Without transactions, there is no line with totals.
    end_of_table=re.compile(
        r"Total Subtracted/Added|\d{2}/\d{2}/\d{2} Closing Balance"
    ),
)
_ACCOUNT_NUMBER = re.compile(
    r"(?<=Checking )\d{10}$|(?<=Savings )\d{10}$|^\d{10}(?= Beginning Balance)",
    re.MULTILINE,
)
_LAST_DAY = re.compile(r"(?<= - )([A-Z][a-z]{2})[a-z]* (\d{1,2}, \d{4})")


def _build_citi_checking_statement_etl(path: Path) -> ETL:
    return ETL(
        extractors={
            "citi_statement": build_pdf_statement_reader(
                path,
                _STATEMENT_LAYOUT,
                find_annotations=_find_account_number_and_last_day,
            )
        },
        transformer=_transform_citi_checking_statement,
        loader=return_only(),
    )


def _find_account_number_and_last_day(document_text: str) -> dict[str, str]:
    account_numbers = set(_ACCOUNT_NUMBER.findall(document_text))
    if len(account_numbers) != 1:
        raise InvalidDataError(
            f"Citi statement with {len(account_numbers)} accounts instead of 1"
        )
    return {
        "account_number": account_numbers.pop(),
        "last_day": " ".join(find_first_match(document_text, _LAST_DAY).groups()),
    }


def _transform_citi_checking_statement(
    citi_statement: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    account_number = citi_statement.annotations["account_number"]
    statement_description = pl.concat_str(
        "Description", "Details", separator=" ", ignore_nulls=True
    )
    last_day = datetime.strptime(citi_statement.annotations["last_day"], "%b %d, %Y")
    lazy_frame_with_years = add_year_from_statement_period(
        citi_statement.lazy_frame, column="Date", last_day=last_day
    )
    transactions = lazy_frame_with_years.filter(
        pl.col("Description") != "Opening Balance"
    ).select(
        pl.col("Date").alias("Posting Date"),
        pl.lit(f"XXX{account_number[-3:]}").alias("Account"),
        statement_description.alias("Statement Description"),
        # Negative, as in the CSV exports.
        ("-" + pl.col("Amount Subtracted")).alias("Debit"),
        pl.col("Amount Added").alias("Credit"),
        "Balance",
    )
    lazy_frame_with_localized_dates = localize_dates_in_timezone(
        transactions,
        columns=["Posting Date"],
        date_format="%m/%d/%Y",
        timezone="America/New_York",
    )
    lazy_frame_with_usd_str_to_decimal = convert_usd_string_to_decimal(
        lazy_frame_with_localized_dates,
        columns=["Debit", "Credit", "Balance"],
        total_digits=18,
        digits_after_decimal_point=2,
    )
    lazy_frame_with_positions = number_entries_within_day(
        lazy_frame_with_usd_str_to_decimal,
        date_column="Posting Date",
        newest_first=False,
    )
    return AnnotatedLazyFrame(
        lazy_frame=number_repeated_rows(
            lazy_frame_with_positions,
            columns_to_match=_COLUMNS_IDENTIFYING_A_TRANSACTION,
        ),
        annotations=citi_statement.annotations,
    )
