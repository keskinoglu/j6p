import re
from pathlib import Path

import polars as pl

from j6p.common_transformations import (
    convert_string_to_unsigned_integer,
    convert_usd_string_to_decimal,
    localize_dates_in_timezone,
    number_entries_within_day,
    number_repeated_rows,
    rename_columns,
    reorder_columns,
)
from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Loader
from j6p.data_pipeline.extractors import json_reader


def build_schwab_banking_json_etl(path: Path, *, loader: Loader) -> ETL:
    return ETL(
        extractors={"schwab_export": json_reader(path)},
        transformer=transform_schwab_banking_json,
        loader=loader,
    )


def transform_schwab_banking_json(
    schwab_export: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    source_path = schwab_export.annotations["source_path"]

    posted_transactions = _extract_records_under_key(
        schwab_export.lazy_frame, key="PostedTransactions"
    )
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
        column_names_left_to_right=["Posting Date", "Account"],
    )
    lazy_frame_with_positions = number_entries_within_day(
        lazy_frame_with_reordered_columns,
        date_column="Posting Date",
        newest_first=True,
    )
    lazy_frame_with_occurrences = number_repeated_rows(lazy_frame_with_positions)

    transformed_annotated_lazy_frame = AnnotatedLazyFrame(
        lazy_frame=lazy_frame_with_occurrences,
        annotations=schwab_export.annotations,
    )
    return transformed_annotated_lazy_frame


def _extract_records_under_key(lazy_frame: pl.LazyFrame, key: str) -> pl.LazyFrame:
    return lazy_frame.select(pl.col(key).explode()).unnest(key)


def _add_new_schwab_account_column_from_filename(
    lazy_frame: pl.LazyFrame, source_path: Path
) -> pl.LazyFrame:
    account = re.match(r"(.*?XXX\d+)", source_path.name).group(1)
    lazy_frame_with_account = lazy_frame.with_columns(pl.lit(account).alias("Account"))
    return lazy_frame_with_account
