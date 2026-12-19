import re
from pathlib import Path

import polars as pl

from j6p.common_transformations import (
    build_duplicate_transactions_merger,
    build_running_balance_check,
    localize_dates_in_timezone,
    number_entries_within_day,
    number_repeated_rows,
    rename_columns,
)
from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Extractor, Loader
from j6p.data_pipeline.loaders import return_only

_HEADER_PREFIX = "Buchung;"
_ENCODING = "latin-1"
_CURRENCY_COLUMNS = ["Währung", "Währung_duplicated_0"]
_COLUMNS_IDENTIFYING_A_TRANSACTION = [
    "Account",
    "Posting Date",
    "Amount (EUR)",
    "Balance (EUR)",
]
_CHECKING_SCHEMA = pl.Schema(
    {
        "Posting Date": pl.Datetime(time_zone="Europe/Berlin"),
        "Value Date": pl.Datetime(time_zone="Europe/Berlin"),
        "Account": pl.String,
        "Payer/Payee": pl.String,
        "Transaction Type": pl.String,
        "Note": pl.String,
        "Description": pl.String,
        "Reference": pl.String,
        "Balance (EUR)": pl.Decimal(18, 2),
        "Amount (EUR)": pl.Decimal(18, 2),
    }
)
_GERMAN_TO_ENGLISH_COLUMN_NAMES = {
    "Buchung": "Posting Date",
    "Wertstellungsdatum": "Value Date",
    "Auftraggeber/Empfänger": "Payer/Payee",
    "Buchungstext": "Transaction Type",
    "Notiz": "Note",
    "Verwendungszweck": "Description",
    "Referenz": "Reference",
    "Saldo": "Balance (EUR)",
    "Betrag": "Amount (EUR)",
}
_GERMAN_TO_ENGLISH_TRANSACTION_TYPES = {
    "Lastschrift": "Direct debit",
    "Gutschrift": "Credit",
    "Gutschrift Echtzeitüberweisung": "Instant transfer credit",
    "Echtzeitüberweisung": "Instant transfer",
    "Dauerauftrag / Terminueberweisung": "Standing/Scheduled transfer",
    "Gehalt/Rente": "Salary/Pension",
    "Bezüge": "Salary/Benefits",
    "Überweisung": "Transfer",
    "Entgelt": "Fee",
}


def build_ing_de_checking_etl(
    folder: Path, *, loader: Loader, allow_balance_mismatches: bool = False
) -> ETL:
    csv_paths = sorted(folder.glob("*.csv", case_sensitive=False))
    if not csv_paths:
        raise FileNotFoundError(f"No ING CSV files in {folder}")

    merged_transactions = ETL(
        extractors={
            path.name: _build_ing_de_checking_csv_etl(path) for path in csv_paths
        },
        transformer=build_duplicate_transactions_merger(
            schema=_CHECKING_SCHEMA,
            columns_to_match=_COLUMNS_IDENTIFYING_A_TRANSACTION,
            columns_to_sort_by=["Account", "Posting Date"],
        ),
        loader=return_only(),
    )
    return ETL(
        extractors={"transactions": merged_transactions},
        transformer=build_running_balance_check(
            balance_column="Balance (EUR)",
            change_in_balance=pl.col("Amount (EUR)"),
            allow_balance_mismatches=allow_balance_mismatches,
        ),
        loader=loader,
    )


def _build_ing_de_checking_csv_etl(path: Path) -> ETL:
    return ETL(
        extractors={"ing_export": _build_ing_de_csv_reader(path)},
        transformer=_transform_ing_de_checking_csv,
        loader=return_only(),
    )


def _build_ing_de_csv_reader(path: Path) -> Extractor:
    def extractor() -> AnnotatedLazyFrame:
        lazy_frame = pl.read_csv(
            path,
            separator=";",
            infer_schema=False,
            skip_rows=_count_lines_before_header(path),
            encoding=_ENCODING,
        ).lazy()
        return AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations={"source_path": path}
        )

    return extractor


def _count_lines_before_header(path: Path) -> int:
    with open(path, encoding=_ENCODING) as file:
        for line_index, line in enumerate(file):
            if line.startswith(_HEADER_PREFIX):
                return line_index
    raise ValueError(f"No header row starting with {_HEADER_PREFIX!r} in {path}")


def _transform_ing_de_checking_csv(
    ing_export: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    _raise_if_any_currency_is_not_eur(ing_export)
    lazy_frame_without_currencies = ing_export.lazy_frame.drop(_CURRENCY_COLUMNS)
    # ING only includes Notiz and Referenz if they were chosen when exporting.
    present_columns = lazy_frame_without_currencies.collect_schema().names()
    lazy_frame_with_english_column_names = rename_columns(
        lazy_frame_without_currencies,
        old_to_new_column_names={
            german: english
            for german, english in _GERMAN_TO_ENGLISH_COLUMN_NAMES.items()
            if german in present_columns
        },
    )
    lazy_frame_with_english_transaction_types = (
        lazy_frame_with_english_column_names.with_columns(
            pl.col("Transaction Type").replace(_GERMAN_TO_ENGLISH_TRANSACTION_TYPES)
        )
    )
    lazy_frame_with_account = _add_new_ing_de_account_column_from_filename(
        lazy_frame_with_english_transaction_types,
        source_path=ing_export.annotations["source_path"],
    )
    lazy_frame_with_localized_dates = localize_dates_in_timezone(
        lazy_frame_with_account,
        columns=["Posting Date", "Value Date"],
        date_format="%d.%m.%Y",
        timezone="Europe/Berlin",
    )
    lazy_frame_with_decimal_amounts = _convert_german_numbers_to_decimal(
        lazy_frame_with_localized_dates, columns=["Balance (EUR)", "Amount (EUR)"]
    )
    lazy_frame_with_positions = number_entries_within_day(
        lazy_frame_with_decimal_amounts,
        date_column="Posting Date",
        newest_first=True,
    )
    lazy_frame_with_occurrences = number_repeated_rows(
        lazy_frame_with_positions, columns_to_match=_COLUMNS_IDENTIFYING_A_TRANSACTION
    )
    return AnnotatedLazyFrame(
        lazy_frame=lazy_frame_with_occurrences, annotations=ing_export.annotations
    )


def _raise_if_any_currency_is_not_eur(ing_export: AnnotatedLazyFrame) -> None:
    rows_not_in_eur = ing_export.lazy_frame.filter(
        pl.any_horizontal(pl.col(_CURRENCY_COLUMNS).ne_missing("EUR"))
    ).collect()
    if not rows_not_in_eur.is_empty():
        raise ValueError(
            f"{rows_not_in_eur.height} rows are not in EUR in "
            f"{ing_export.annotations['source_path']}"
        )


def _add_new_ing_de_account_column_from_filename(
    lazy_frame: pl.LazyFrame, source_path: Path
) -> pl.LazyFrame:
    iban = re.match(r"Umsatzanzeige_([A-Z]{2}\d+)_", source_path.name).group(1)
    return lazy_frame.with_columns(pl.lit(f"XXX{iban[-3:]}").alias("Account"))


def _convert_german_numbers_to_decimal(
    lazy_frame: pl.LazyFrame, columns: list[str]
) -> pl.LazyFrame:
    return lazy_frame.with_columns(
        pl.col(columns)
        .str.replace_all(".", "", literal=True)
        .str.replace(",", ".", literal=True)
        .cast(pl.Decimal(18, 2))
    )
