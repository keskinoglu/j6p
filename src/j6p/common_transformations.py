from collections.abc import Mapping

import polars as pl

OCCURRENCE_COLUMN = "_occurrence"
POSITION_IN_DAY_COLUMN = "_position_in_day"


def rename_columns(
    lazy_frame: pl.LazyFrame,
    old_to_new_column_names: Mapping[str, str],
) -> pl.LazyFrame:
    return lazy_frame.rename(old_to_new_column_names)


def reorder_columns(
    lazy_frame: pl.LazyFrame,
    column_names_left_to_right: list[str],
) -> pl.LazyFrame:
    leading_columns = [pl.col(name) for name in column_names_left_to_right]
    remaining_columns = pl.all().exclude(*column_names_left_to_right)

    lazy_frame_with_reordered_columns = lazy_frame.select(
        *leading_columns, remaining_columns
    )

    return lazy_frame_with_reordered_columns


def localize_dates_in_timezone(
    lazy_frame: pl.LazyFrame,
    columns: list[str],
    date_format: str,
    timezone: str,
) -> pl.LazyFrame:
    parsed_dates = pl.col(*columns).str.to_datetime(date_format)
    localized_dates = parsed_dates.dt.replace_time_zone(timezone)

    lazy_frame_with_localized_dates = lazy_frame.with_columns(localized_dates)

    return lazy_frame_with_localized_dates


def number_entries_within_day(
    lazy_frame: pl.LazyFrame, date_column: str, *, newest_first: bool
) -> pl.LazyFrame:
    day = pl.col(date_column).dt.date()
    row_in_day = pl.int_range(pl.len())
    position_from_oldest = pl.len() - 1 - row_in_day if newest_first else row_in_day
    return lazy_frame.with_columns(
        position_from_oldest.over(day).cast(pl.UInt32).alias(POSITION_IN_DAY_COLUMN)
    )


def number_repeated_rows(
    lazy_frame: pl.LazyFrame, columns_to_ignore: list[str] | None = None
) -> pl.LazyFrame:
    ignored = {POSITION_IN_DAY_COLUMN, *(columns_to_ignore or [])}
    column_names = [
        name for name in lazy_frame.collect_schema().names() if name not in ignored
    ]
    occurrence_of_identical_row = pl.int_range(pl.len()).over(column_names)

    lazy_frame_with_occurrences = lazy_frame.with_columns(
        occurrence_of_identical_row.alias(OCCURRENCE_COLUMN)
    )

    return lazy_frame_with_occurrences


def convert_usd_string_to_decimal(
    lazy_frame: pl.LazyFrame,
    columns: list[str],
    total_digits: int,
    digits_after_decimal_point: int,
) -> pl.LazyFrame:
    expression_to_strip_usd_formatting = (
        pl.col(*columns)
        .str.replace_all(",", "", literal=True)
        .str.replace("$", "", literal=True)
    )

    expression_to_cast_as_decimal = expression_to_strip_usd_formatting.cast(
        pl.Decimal(precision=total_digits, scale=digits_after_decimal_point),
        strict=False,
    )
    lazy_frame_with_decimal_amounts = lazy_frame.with_columns(
        expression_to_cast_as_decimal
    )

    new_column_names_with_usd_suffix = {name: f"{name} (USD)" for name in columns}
    lazy_frame_with_usd_suffixed_columns = lazy_frame_with_decimal_amounts.rename(
        new_column_names_with_usd_suffix
    )

    return lazy_frame_with_usd_suffixed_columns


def convert_string_to_unsigned_integer(
    lazy_frame: pl.LazyFrame,
    columns: list[str],
    integer_type: pl.DataType,
) -> pl.LazyFrame:
    expression_to_cast_strings_to_integers = pl.col(*columns).cast(
        integer_type, strict=False
    )
    lazy_frame_with_unsigned_integer_columns = lazy_frame.with_columns(
        expression_to_cast_strings_to_integers
    )

    return lazy_frame_with_unsigned_integer_columns
