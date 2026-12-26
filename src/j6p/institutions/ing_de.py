import re
from pathlib import Path

import polars as pl

from j6p.bank_normalization import (
    TransactionType,
    build_normalized_bank_etl,
    select_normalized_columns,
    translate_bank_type,
)
from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Extractor, Loader
from j6p.data_pipeline.loaders import return_only
from j6p.data_pipeline.validation import (
    stop_if_columns_changed,
    warn_about_unused_files,
)
from j6p.utils.common_transformations import (
    build_duplicate_transactions_merger,
    localize_dates_in_timezone,
    number_entries_within_day,
    number_repeated_rows,
    rename_columns,
)

# --- Checking: normalized ---


def build_normalized_ing_de_checking_etl(
    ing_de_checking: ETL,
    *,
    known_balances: ETL,
    internal_counterparties: Extractor,
    loader: Loader,
) -> ETL:
    return build_normalized_bank_etl(
        {"transactions_from_all_files": ing_de_checking},
        normalizer=_normalize_ing_de_checking,
        known_balances=known_balances,
        internal_counterparties=internal_counterparties,
        loader=loader,
    )


_TYPES = {
    "Bezüge": TransactionType.BANK_TRANSFER,
    "Dauerauftrag / Terminueberweisung": TransactionType.BANK_TRANSFER,
    "Echtzeitüberweisung": TransactionType.BANK_TRANSFER,
    "Entgelt": TransactionType.FEE,
    "Gehalt/Rente": TransactionType.BANK_TRANSFER,
    "Gutschrift": TransactionType.BANK_TRANSFER,
    "Gutschrift Echtzeitüberweisung": TransactionType.BANK_TRANSFER,
    "Lastschrift": TransactionType.DIRECT_DEBIT,
    "Überweisung": TransactionType.BANK_TRANSFER,
    # TODO: returned payments, wording unknown
}


def _normalize_ing_de_checking(
    transactions_from_all_files: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    # ING calls these direct debits, or credits when refunded; only the payee differs.
    payee = pl.col("Payer/Payee")
    transaction_type = (
        pl.when(payee.str.starts_with("Bargeldauszahlung"))
        .then(pl.lit(TransactionType.CASH_WITHDRAWAL))
        .when(payee.str.starts_with("VISA "))
        .then(pl.lit(TransactionType.CARD_PAYMENT))
        .otherwise(
            translate_bank_type(pl.col("Transaction Type"), _TYPES, source="ING")
        )
    )
    normalized_transactions = select_normalized_columns(
        transactions_from_all_files.lazy_frame,
        posting_date=pl.col("Posting Date"),
        institution=pl.lit("ING"),
        account=pl.col("Account"),
        currency=pl.lit("EUR"),
        amount=pl.col("Amount (EUR)"),
        fee=pl.lit(None),
        bank_balance=pl.col("Balance (EUR)"),
        transaction_type=transaction_type,
        bank_type=pl.col("Transaction Type"),
        counterparty=pl.col("Payer/Payee"),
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


def build_ing_de_checking_etl(folder: Path, *, loader: Loader) -> ETL:
    csv_paths = sorted(folder.glob("*.csv", case_sensitive=False))
    if not csv_paths:
        raise FileNotFoundError(f"No ING CSV files in {folder}")
    warn_about_unused_files(folder, used_paths=csv_paths)

    return ETL(
        extractors={
            path.name: _build_ing_de_checking_csv_etl(path) for path in csv_paths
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


_HEADER_PREFIX = "Buchung;"
_ENCODING = "latin-1"
_CURRENCY_COLUMNS = ["Währung", "Währung_duplicated_0"]
# ING only includes these if they were chosen when exporting.
_OPTIONAL_COLUMNS = ["Notiz", "Referenz"]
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
_REQUIRED_COLUMNS = [
    "Buchung",
    "Wertstellungsdatum",
    "Auftraggeber/Empfänger",
    "Buchungstext",
    "Verwendungszweck",
    "Saldo",
    "Betrag",
    *_CURRENCY_COLUMNS,
]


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
    lazy_frame_with_all_columns = stop_if_columns_changed(
        ing_export.lazy_frame,
        expected_columns=_REQUIRED_COLUMNS,
        optional_columns=_OPTIONAL_COLUMNS,
    )
    lazy_frame_without_currencies = _keep_amounts_only_if_in_eur(
        lazy_frame_with_all_columns
    ).drop(_CURRENCY_COLUMNS)
    lazy_frame_with_english_column_names = rename_columns(
        lazy_frame_without_currencies,
        old_to_new_column_names=_GERMAN_TO_ENGLISH_COLUMN_NAMES,
    )
    lazy_frame_with_account = _add_new_ing_de_account_column_from_filename(
        lazy_frame_with_english_column_names,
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


def _keep_amounts_only_if_in_eur(ing_export: pl.LazyFrame) -> pl.LazyFrame:
    # The strict cast fails on any other currency. The amounts have to depend on it,
    # because Polars skips calculations whose result is not used.
    currencies = (
        pl.col(_CURRENCY_COLUMNS).fill_null("no currency").cast(pl.Enum(["EUR"]))
    )
    return ing_export.with_columns(
        pl.when(pl.all_horizontal(currencies == "EUR")).then(pl.col("Saldo", "Betrag"))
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
