from pathlib import Path

import polars as pl

from j6p.common_transformations import (
    build_duplicate_transactions_merger,
    localize_dates_in_timezone,
    number_entries_within_day,
    number_repeated_rows,
    rename_columns,
)
from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Loader
from j6p.data_pipeline.extractors import csv_reader
from j6p.data_pipeline.loaders import return_only

# Wise reuses an ID when one card payment draws on several currencies.
_COLUMNS_IDENTIFYING_A_TRANSACTION = ["ID", "Source Currency"]
_TRANSACTIONS_SCHEMA = pl.Schema(
    {
        "Created On": pl.Datetime(time_zone="UTC"),
        "Finished On": pl.Datetime(time_zone="UTC"),
        "Direction": pl.String,
        "ID": pl.String,
        "Status": pl.String,
        "Source Fee Amount": pl.Decimal(18, 2),
        "Source Fee Currency": pl.String,
        "Source Name": pl.String,
        "Source Amount (After Fees)": pl.Decimal(18, 2),
        "Source Currency": pl.String,
        "Target Name": pl.String,
        "Target Amount (After Fees)": pl.Decimal(18, 2),
        "Target Currency": pl.String,
        "Exchange Rate": pl.Float64,
        "Reference": pl.String,
        "Created By": pl.String,
        "Category": pl.String,
        "Note": pl.String,
    }
)


def build_wise_transactions_etl(folder: Path, *, loader: Loader) -> ETL:
    # Wise file names contain dates and the first file wins when duplicates differ,
    # so newest first keeps the latest version, e.g. REFUNDED instead of COMPLETED.
    # TODO: find the latest version without relying on file names.
    csv_paths = sorted(folder.glob("*.csv", case_sensitive=False), reverse=True)
    if not csv_paths:
        raise FileNotFoundError(f"No Wise CSV files in {folder}")

    return ETL(
        extractors={path.name: _build_wise_csv_etl(path) for path in csv_paths},
        transformer=build_duplicate_transactions_merger(
            schema=_TRANSACTIONS_SCHEMA,
            columns_to_match=_COLUMNS_IDENTIFYING_A_TRANSACTION,
            columns_to_sort_by=["Finished On"],
        ),
        loader=loader,
    )


def _build_wise_csv_etl(path: Path) -> ETL:
    return ETL(
        extractors={"wise_export": csv_reader(path)},
        transformer=_transform_wise_csv,
        loader=return_only(),
    )


def _transform_wise_csv(wise_export: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
    # TODO: warn about unknown statuses; they are dropped for now.
    settled_transactions = wise_export.lazy_frame.filter(
        pl.col("Status").is_in(["COMPLETED", "REFUNDED"])
    ).drop("Batch", "Target fee amount", "Target fee currency")
    lazy_frame_with_title_case_column_names = rename_columns(
        settled_transactions,
        old_to_new_column_names={
            "Created on": "Created On",
            "Finished on": "Finished On",
            "Source fee amount": "Source Fee Amount",
            "Source fee currency": "Source Fee Currency",
            "Source name": "Source Name",
            "Source amount (after fees)": "Source Amount (After Fees)",
            "Source currency": "Source Currency",
            "Target name": "Target Name",
            "Target amount (after fees)": "Target Amount (After Fees)",
            "Target currency": "Target Currency",
            "Exchange rate": "Exchange Rate",
            "Created by": "Created By",
        },
    )
    lazy_frame_with_localized_dates = localize_dates_in_timezone(
        lazy_frame_with_title_case_column_names,
        columns=["Created On", "Finished On"],
        date_format="%Y-%m-%d %H:%M:%S",
        timezone="UTC",
    )
    lazy_frame_with_numbers = lazy_frame_with_localized_dates.with_columns(
        pl.col(
            "Source Fee Amount",
            "Source Amount (After Fees)",
            "Target Amount (After Fees)",
        ).cast(pl.Decimal(18, 2)),
        pl.col("Exchange Rate").cast(pl.Float64),
    )
    lazy_frame_with_positions = number_entries_within_day(
        lazy_frame_with_numbers, date_column="Finished On", newest_first=True
    )
    lazy_frame_with_occurrences = number_repeated_rows(
        lazy_frame_with_positions, columns_to_match=_COLUMNS_IDENTIFYING_A_TRANSACTION
    )
    return AnnotatedLazyFrame(
        lazy_frame=lazy_frame_with_occurrences, annotations=wise_export.annotations
    )
