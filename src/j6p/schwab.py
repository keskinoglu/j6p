import re
import warnings
from datetime import date, datetime
from pathlib import Path

import polars as pl

from j6p.common_transformations import (
    OCCURRENCE_COLUMN,
    POSITION_IN_DAY_COLUMN,
    convert_string_to_unsigned_integer,
    convert_usd_string_to_decimal,
    localize_dates_in_timezone,
    number_entries_within_day,
    number_repeated_rows,
    rename_columns,
    reorder_columns,
)
from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Loader, Transformer
from j6p.data_pipeline.extractors import csv_reader, json_reader
from j6p.data_pipeline.loaders import return_only
from j6p.schwab_statements_pdf import build_schwab_banking_statement_pdf_reader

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
        POSITION_IN_DAY_COLUMN: pl.UInt32,
        OCCURRENCE_COLUMN: pl.Int64,
    }
)


def build_schwab_checking_etl(
    folder: Path, *, loader: Loader, allow_balance_mismatches: bool = False
) -> ETL:
    json_paths = sorted(folder.glob("*.json", case_sensitive=False))
    csv_paths = sorted(folder.glob("*.csv", case_sensitive=False))
    statement_paths = sorted(folder.glob("*.pdf", case_sensitive=False))
    if not (json_paths or csv_paths or statement_paths):
        raise FileNotFoundError(f"No Schwab JSON, CSV or PDF files in {folder}")

    merged_transactions = ETL(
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
        transformer=_merge_duplicate_transactions,
        loader=return_only(),
    )
    return ETL(
        extractors={"transactions": merged_transactions},
        transformer=_build_running_balance_check(
            allow_balance_mismatches=allow_balance_mismatches
        ),
        loader=loader,
    )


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


def _merge_duplicate_transactions(**files: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
    no_transactions = pl.LazyFrame(schema=_CHECKING_SCHEMA)
    stacked_transactions = pl.concat(
        [no_transactions, *(file.lazy_frame for file in files.values())],
        how="diagonal",
    )
    merged_transactions = (
        stacked_transactions.group_by(
            *_COLUMNS_IDENTIFYING_A_TRANSACTION, OCCURRENCE_COLUMN
        )
        .agg(pl.all().drop_nulls().first())
        .sort("Account", "Posting Date", POSITION_IN_DAY_COLUMN)
        .select(_CHECKING_SCHEMA.names())
        .drop(POSITION_IN_DAY_COLUMN, OCCURRENCE_COLUMN)
    )
    return AnnotatedLazyFrame(
        lazy_frame=merged_transactions,
        annotations={
            "children": {name: file.annotations for name, file in files.items()}
        },
    )


def _build_running_balance_check(*, allow_balance_mismatches: bool) -> Transformer:
    def transformer(transactions: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
        data_frame = transactions.lazy_frame.collect()

        mismatches = _find_balance_mismatches(data_frame)
        if not mismatches.is_empty():
            places = ", ".join(
                f"{account} on {posting_date:%Y-%m-%d}"
                for account, posting_date in mismatches.rows()
            )
            message = (
                "Balances don't add up, so a file is missing or a duplicate got "
                f"through: {places}"
            )
            if not allow_balance_mismatches:
                raise ValueError(message)
            warnings.warn(message, stacklevel=2)

        return AnnotatedLazyFrame(
            lazy_frame=data_frame.lazy(), annotations=transactions.annotations
        )

    return transformer


def _find_balance_mismatches(transactions: pl.DataFrame) -> pl.DataFrame:
    previous_balance = pl.col("Balance (USD)").shift(1).over("Account")
    expected_balance = (
        previous_balance
        + pl.col("Deposit (USD)").fill_null(0)
        - pl.col("Withdrawal (USD)").fill_null(0)
    )
    is_first_of_account = pl.int_range(pl.len()).over("Account") == 0
    return transactions.filter(
        ~is_first_of_account & pl.col("Balance (USD)").ne_missing(expected_balance)
    ).select("Account", "Posting Date")


def build_schwab_banking_json_etl(path: Path, *, loader: Loader) -> ETL:
    return ETL(
        extractors={"schwab_export": json_reader(path)},
        transformer=transform_schwab_banking_json,
        loader=loader,
    )


def build_schwab_banking_csv_etl(path: Path, *, loader: Loader) -> ETL:
    return ETL(
        extractors={"schwab_export": csv_reader(path)},
        transformer=transform_schwab_banking_csv,
        loader=loader,
    )


def transform_schwab_banking_json(
    schwab_export: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    posted_transactions = _extract_records_under_key(
        schwab_export.lazy_frame, key="PostedTransactions"
    )
    cleaned_transactions = _clean_posted_transactions(
        posted_transactions, source_path=schwab_export.annotations["source_path"]
    )
    return AnnotatedLazyFrame(
        lazy_frame=cleaned_transactions, annotations=schwab_export.annotations
    )


def transform_schwab_banking_csv(
    schwab_export: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    posted_transactions = schwab_export.lazy_frame.filter(
        pl.col("Status") == "Posted"
    ).drop("Status")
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


def _extract_records_under_key(lazy_frame: pl.LazyFrame, key: str) -> pl.LazyFrame:
    return lazy_frame.select(pl.col(key).explode()).unnest(key)


def _add_new_schwab_account_column_from_filename(
    lazy_frame: pl.LazyFrame, source_path: Path
) -> pl.LazyFrame:
    account = re.match(r"(.*?XXX\d+)", source_path.name).group(1)
    lazy_frame_with_account = lazy_frame.with_columns(pl.lit(account).alias("Account"))
    return lazy_frame_with_account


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


def _add_new_schwab_account_column_from_account_number(
    lazy_frame: pl.LazyFrame, account_number: str
) -> pl.LazyFrame:
    account = f"Schwab_Checking_XXX{account_number[-3:]}"
    lazy_frame_with_account = lazy_frame.with_columns(pl.lit(account).alias("Account"))
    return lazy_frame_with_account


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
