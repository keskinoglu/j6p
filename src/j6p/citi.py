import re
from pathlib import Path

import polars as pl

from j6p.common_transformations import (
    build_duplicate_transactions_merger,
    convert_usd_string_to_decimal,
    localize_dates_in_timezone,
    number_entries_within_day,
    number_repeated_rows,
    rename_columns,
)
from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Extractor, Loader
from j6p.data_pipeline.extractors import csv_reader
from j6p.data_pipeline.loaders import return_only
from j6p.normalized_bank import build_normalized_bank_etl, select_normalized_columns
from j6p.validation import (
    InvalidDataError,
    stop_if_columns_changed,
    validate,
    warn_about_unused_files,
)

# --- Checking: normalized ---


def build_normalized_citi_checking_etl(
    citi_checking: ETL,
    *,
    known_balances: ETL,
    internal_counterparties: Extractor,
    loader: Loader,
    allow_adjustments: bool = False,
) -> ETL:
    return build_normalized_bank_etl(
        {"transactions_from_all_files": citi_checking},
        normalizer=_normalize_citi_checking,
        known_balances=known_balances,
        internal_counterparties=internal_counterparties,
        allow_adjustments=allow_adjustments,
        loader=loader,
    )


def _normalize_citi_checking(
    transactions_from_all_files: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    normalized_transactions = select_normalized_columns(
        transactions_from_all_files.lazy_frame,
        posting_date=pl.col("Posting Date"),
        institution=pl.lit("Citi"),
        account=pl.col("Account"),
        currency=pl.lit("USD"),
        # Citi already writes debits as negative amounts.
        amount=pl.col("Credit (USD)").fill_null(0) + pl.col("Debit (USD)").fill_null(0),
        fee=pl.lit(None),
        bank_balance=pl.lit(None),
        bank_type=pl.lit(None),
        counterparty=pl.col("Description"),
        description=pl.col("Description"),
    )
    return AnnotatedLazyFrame(
        lazy_frame=normalized_transactions,
        annotations=transactions_from_all_files.annotations,
    )


# --- Checking: all files combined ---


_COLUMNS_IDENTIFYING_A_TRANSACTION = [
    "Account",
    "Posting Date",
    "Description",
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
    }
)


def build_citi_checking_etl(folder: Path, *, loader: Loader) -> ETL:
    csv_paths = sorted(folder.glob("*.csv", case_sensitive=False))
    if not csv_paths:
        raise FileNotFoundError(f"No Citi CSV files in {folder}")
    warn_about_unused_files(folder, used_paths=csv_paths)

    return ETL(
        extractors={
            path.name: _build_citi_checking_csv_etl(path) for path in csv_paths
        },
        transformer=build_duplicate_transactions_merger(
            schema=_CHECKING_SCHEMA,
            columns_to_match=_COLUMNS_IDENTIFYING_A_TRANSACTION,
            columns_to_sort_by=["Account", "Posting Date"],
            date_column="Posting Date",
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
