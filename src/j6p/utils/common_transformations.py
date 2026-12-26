from collections.abc import Mapping

import polars as pl
import polars.selectors as cs

from j6p.data_pipeline import AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Transformer
from j6p.data_pipeline.validation import SourcesDisagree, validate

OCCURRENCE_COLUMN = "_occurrence"
POSITION_IN_DAY_COLUMN = "_position_in_day"


def rename_columns(
    lazy_frame: pl.LazyFrame,
    old_to_new_column_names: Mapping[str, str],
) -> pl.LazyFrame:
    return lazy_frame.rename(old_to_new_column_names)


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
    lazy_frame: pl.LazyFrame, columns_to_match: list[str]
) -> pl.LazyFrame:
    # Assumes every file holds all of a day's identical transactions: if two files
    # each hold a different one, both are numbered 0 and get merged into one.
    # TODO: review this assumption.
    occurrence_from_oldest = pl.int_range(pl.len()).over(
        columns_to_match, order_by=POSITION_IN_DAY_COLUMN
    )
    return lazy_frame.with_columns(occurrence_from_oldest.alias(OCCURRENCE_COLUMN))


def convert_usd_string_to_decimal(
    lazy_frame: pl.LazyFrame,
    columns: list[str],
    total_digits: int,
    digits_after_decimal_point: int,
) -> pl.LazyFrame:
    expression_to_strip_usd_formatting = (
        pl.col(*columns)
        .str.replace(r"^\((.*)\)$|^(.*)-$", r"-${1}${2}")
        .str.replace_all(",", "", literal=True)
        .str.replace("$", "", literal=True)
        .replace("", None)
    )

    expression_to_cast_as_decimal = expression_to_strip_usd_formatting.cast(
        pl.Decimal(precision=total_digits, scale=digits_after_decimal_point)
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


def build_duplicate_transactions_merger(
    *,
    schema: pl.Schema,
    columns_to_match: list[str],
    columns_to_sort_by: list[str],
    date_column: str,
    balance_column: str | None = None,
) -> Transformer:
    columns_to_compare = [name for name in schema if name not in columns_to_match]
    # TODO: consider a more robust approach.
    # Light attempt to hide sensitive data in warning.
    columns_to_show = [
        name
        for name in columns_to_match
        if name != "Account" and not schema[name].is_decimal()
    ]

    file_has_balances = (
        pl.col(balance_column).is_not_null().any().over("_file")
        if balance_column
        else pl.lit(True)
    )

    def transformer(**files: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
        no_transactions = pl.LazyFrame(
            schema={
                **schema,
                "_file": pl.String,
                "_file_ends": schema[date_column],
                OCCURRENCE_COLUMN: pl.Int64,
                POSITION_IN_DAY_COLUMN: pl.UInt32,
            }
        )
        stacked_transactions = pl.concat(
            [
                no_transactions,
                *(
                    file.lazy_frame.with_columns(
                        _file=pl.lit(name), _file_ends=pl.col(date_column).max()
                    )
                    for name, file in files.items()
                ),
            ],
            how="diagonal",
        )
        # The file with the newest transaction wins when duplicates disagree.
        merged_transactions = (
            stacked_transactions.with_columns(
                pl.when(file_has_balances)
                .then(POSITION_IN_DAY_COLUMN)
                .alias("_proven_position")
            )
            .sort("_file_ends", descending=True, nulls_last=True, maintain_order=True)
            .group_by(*columns_to_match, OCCURRENCE_COLUMN)
            .agg(
                pl.all().drop_nulls().first(),
                (pl.col(columns_to_compare).drop_nulls().n_unique() > 1).name.suffix(
                    "_differs"
                ),
                pl.col(columns_to_compare)
                .drop_nulls()
                .unique(maintain_order=True)
                .cast(pl.String)
                .str.join(" | ")
                .name.suffix("_values"),
                pl.col("_file").unique().sort().str.join(", ").alias("_files"),
            )
            .with_columns(
                validate(
                    pl.col(name),
                    is_problem=pl.col(f"{name}_differs"),
                    message=f"{name} differs between files",
                    category=SourcesDisagree,
                    details=[
                        *columns_to_show,
                        pl.col(f"{name}_values").alias(name),
                        pl.col("_files").alias("Files"),
                    ],
                )
                for name in columns_to_compare
            )
            .drop(cs.ends_with("_differs", "_values"), "_file", "_files", "_file_ends")
            .sort(
                *columns_to_sort_by,
                pl.coalesce("_proven_position", POSITION_IN_DAY_COLUMN),
            )
            .drop("_proven_position", POSITION_IN_DAY_COLUMN, OCCURRENCE_COLUMN)
        )
        return AnnotatedLazyFrame(
            lazy_frame=reorder_columns(
                merged_transactions, column_names_left_to_right=schema.names()
            ),
            annotations={
                "children": {name: file.annotations for name, file in files.items()}
            },
        )

    return transformer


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
