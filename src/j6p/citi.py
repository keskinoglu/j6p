import re
from pathlib import Path

import polars as pl

from j6p.common_transformations import (
    OCCURRENCE_COLUMN,
    POSITION_IN_DAY_COLUMN,
    convert_usd_string_to_decimal,
    localize_dates_in_timezone,
    number_entries_within_day,
    number_repeated_rows,
    rename_columns,
    reorder_columns,
)
from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Loader
from j6p.data_pipeline.extractors import csv_reader
from j6p.data_pipeline.loaders import return_only

_COLUMNS_IDENTIFYING_A_TRANSACTION = [
    "Account",
    "Posting Date",
    "Description",
    "Debit (USD)",
    "Credit (USD)",
]


def build_citi_checking_etl(folder: Path, *, loader: Loader) -> ETL:
    csv_paths = sorted(folder.glob("*.csv", case_sensitive=False))
    if not csv_paths:
        raise FileNotFoundError(f"No Citi CSV files in {folder}")

    return ETL(
        extractors={
            path.name: _build_citi_checking_csv_etl(path) for path in csv_paths
        },
        transformer=_merge_duplicate_transactions,
        loader=loader,
    )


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
    cleared_transactions = citi_export.lazy_frame.filter(
        pl.col("Status") == "Cleared"
    ).drop("Status")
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
    lazy_frame_with_reordered_columns = reorder_columns(
        lazy_frame_with_usd_str_to_decimal,
        column_names_left_to_right=["Posting Date", "Account"],
    )
    lazy_frame_with_positions = number_entries_within_day(
        lazy_frame_with_reordered_columns,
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


def _merge_duplicate_transactions(**files: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
    stacked_transactions = pl.concat([file.lazy_frame for file in files.values()])
    merged_transactions = (
        stacked_transactions.unique(
            subset=[*_COLUMNS_IDENTIFYING_A_TRANSACTION, OCCURRENCE_COLUMN],
            keep="first",
            maintain_order=True,
        )
        .sort("Account", "Posting Date", POSITION_IN_DAY_COLUMN)
        .drop(POSITION_IN_DAY_COLUMN, OCCURRENCE_COLUMN)
    )
    return AnnotatedLazyFrame(
        lazy_frame=merged_transactions,
        annotations={
            "children": {name: file.annotations for name, file in files.items()}
        },
    )
