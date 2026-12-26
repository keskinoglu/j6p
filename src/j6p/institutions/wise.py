import re
from datetime import date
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
from j6p.data_pipeline.extractors import csv_reader
from j6p.data_pipeline.loaders import return_only
from j6p.data_pipeline.transformers import stack
from j6p.data_pipeline.validation import (
    InvalidDataError,
    SourcesDisagree,
    stop_if_columns_changed,
    validate,
    warn_about_unused_files,
)
from j6p.utils.common_transformations import (
    build_duplicate_transactions_merger,
    localize_dates_in_timezone,
    number_entries_within_day,
    number_repeated_rows,
    rename_columns,
)

# --- Normalized: statements and transaction history combined ---


_TIMEZONE = "Europe/Berlin"
_DIRECT_PAYMENT_ACCOUNT = "wise_direct_payment"
_TOP_UP_ACCOUNT = "wise_top_up"
_TYPES = {
    # Statements; for UNKNOWN, the type in the ID.
    "BALANCE_CASHBACK": TransactionType.INTEREST,
    "CARD": TransactionType.CARD_PAYMENT,
    "CARD_DISPUTE": TransactionType.CARD_PAYMENT,
    "CARD_ORDER_CHECKOUT": TransactionType.FEE,
    "CONVERSION": TransactionType.CURRENCY_CONVERSION,
    "DEPOSIT": TransactionType.BANK_TRANSFER,
    "DIRECT_DEBIT": TransactionType.DIRECT_DEBIT,
    "MONEY_ADDED": TransactionType.BANK_TRANSFER,
    "TRANSFER": TransactionType.BANK_TRANSFER,
    # Transaction history, where not the same as in statements.
    "BALANCE_TRANSACTION": TransactionType.CURRENCY_CONVERSION,
    "CARD_ORDER": TransactionType.FEE,
    "CARD_TRANSACTION": TransactionType.CARD_PAYMENT,
    "DIRECT_DEBIT_TRANSACTION": TransactionType.DIRECT_DEBIT,
    "OPERATIONAL_TRANSACTION": TransactionType.CARD_PAYMENT,
    # TODO: returned payments, wording unknown
}
_AMOUNT_WITH_FEE = pl.col("Source Amount (After Fees)") + pl.col(
    "Source Fee Amount"
).fill_null(0)
_IS_OUT = pl.col("Direction") == "OUT"
_CHANGES_CURRENCY = (pl.col("Direction") != "NEUTRAL") & (
    pl.col("Source Currency") != pl.col("Target Currency")
)
_COUNTERPARTY_CURRENCY = pl.when(_CHANGES_CURRENCY).then(
    pl.when(_IS_OUT).then("Target Currency").otherwise("Source Currency")
)
_COUNTERPARTY_AMOUNT = pl.when(_CHANGES_CURRENCY).then(
    pl.when(_IS_OUT)
    .then(pl.col("Target Amount (After Fees)"))
    .otherwise(_AMOUNT_WITH_FEE)
)


def build_normalized_wise_etl(
    *,
    statements: ETL,
    statement_periods: ETL,
    transaction_history: ETL,
    known_balances: ETL,
    internal_counterparties: Extractor,
    loader: Loader,
) -> ETL:
    return build_normalized_bank_etl(
        {
            "statements": statements,
            "statement_periods": statement_periods,
            "transaction_history": transaction_history,
        },
        normalizer=_normalize_wise,
        known_balances=known_balances,
        internal_counterparties=internal_counterparties,
        loader=loader,
    )


def _normalize_wise(
    statements: AnnotatedLazyFrame,
    statement_periods: AnnotatedLazyFrame,
    transaction_history: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    # Both are used several times below; without cache() Polars rereads their files.
    history = _add_statement_ids_and_types(transaction_history.lazy_frame).cache()
    statement_rows = _compare_with_transaction_history(
        statements.lazy_frame, history
    ).cache()
    periods = statement_periods.lazy_frame
    normalized_transactions = pl.concat(
        [
            _normalize_statements(statement_rows, periods, history),
            _normalize_direct_payments_and_top_ups(statement_rows, periods, history),
            _normalize_dates_without_statements(statement_rows, periods, history),
        ]
    )
    return AnnotatedLazyFrame(
        lazy_frame=normalized_transactions,
        annotations={
            "children": {
                "statements": statements.annotations,
                "statement_periods": statement_periods.annotations,
                "transaction_history": transaction_history.annotations,
            }
        },
    )


# Statements can't be cut off, so a statement row missing from the transaction history
# means a gap in it. A gap with only direct payments in it can't be seen: they are in
# no statement, and the transaction history states no period. Only comparing the other
# banks' transfers to Wise with Wise's own could reveal it.
def _compare_with_transaction_history(
    statements: pl.LazyFrame, transaction_history: pl.LazyFrame
) -> pl.LazyFrame:
    ids = transaction_history.select(
        pl.col("Statement ID").alias("TransferWise ID"),
        pl.lit(True).alias("_found_by_id"),
    ).unique()
    # Some rows have other IDs in each export, but the same second and amount; the
    # transaction history drops the fractions of a second.
    seconds = (
        _split_into_one_row_per_currency(transaction_history)
        .select(
            "Currency",
            pl.col("Amount").cast(pl.Decimal(18, 2)),
            pl.col("Finished On").alias("_second"),
            pl.lit(True).alias("_found_by_second"),
        )
        .unique()
    )
    is_found = pl.any_horizontal("_found_by_id", "_found_by_second").fill_null(False)
    is_cancelled = pl.col("Amount").sum().over("TransferWise ID", "Currency") == 0
    return (
        statements.join(ids, on="TransferWise ID", how="left", maintain_order="left")
        .join(
            seconds,
            left_on=["Currency", "Amount", pl.col("Date Time").dt.truncate("1s")],
            right_on=["Currency", "Amount", "_second"],
            how="left",
            maintain_order="left",
        )
        .with_columns(
            validate(
                pl.col("Date Time"),
                is_problem=~(is_found | is_cancelled),
                message="[Wise] statement rows not in transaction history; "
                "direct payments may be missing",
                category=SourcesDisagree,
                details=["Currency", pl.col("Date Time").dt.date().alias("Day")],
            )
        )
        .drop("_found_by_id", "_found_by_second")
    )


def _add_statement_ids_and_types(transaction_history: pl.LazyFrame) -> pl.LazyFrame:
    type_in_id = pl.col("ID").str.extract(r"^([A-Z_]+)")
    is_cash_withdrawal = (type_in_id == "CARD_TRANSACTION") & (
        pl.col("Category") == "Cash"
    )
    return transaction_history.with_columns(
        pl.col("Finished On").dt.convert_time_zone(_TIMEZONE),
        pl.when(is_cash_withdrawal)
        .then(pl.lit(TransactionType.CASH_WITHDRAWAL))
        .otherwise(
            translate_bank_type(type_in_id, _TYPES, source="Wise transaction history")
        )
        .alias("Type"),
        type_in_id.alias("Bank Type"),
        # The statements call CARD_TRANSACTION-123 just CARD-123.
        pl.col("ID").str.replace("_TRANSACTION-", "-").alias("Statement ID"),
    )


def _normalize_statements(
    statements: pl.LazyFrame,
    statement_periods: pl.LazyFrame,
    transaction_history: pl.LazyFrame,
) -> pl.LazyFrame:
    fees_from_transaction_history = transaction_history.select(
        pl.col("Statement ID").alias("TransferWise ID"),
        pl.col("Source Fee Currency").alias("Currency"),
        pl.col("Source Fee Amount").alias("_history_fee"),
    ).unique(["TransferWise ID", "Currency"])
    counterparties_from_transaction_history = (
        transaction_history.filter(_CHANGES_CURRENCY)
        .select(
            pl.col("Statement ID").alias("TransferWise ID"),
            pl.when(_IS_OUT)
            .then("Source Currency")
            .otherwise("Target Currency")
            .alias("Currency"),
            _COUNTERPARTY_CURRENCY.alias("_counterparty_currency"),
            _COUNTERPARTY_AMOUNT.alias("_counterparty_amount"),
        )
        .unique(["TransferWise ID", "Currency"])
    )
    cash_withdrawals = (
        transaction_history.filter(pl.col("Type") == TransactionType.CASH_WITHDRAWAL)
        .select(
            pl.col("Statement ID").alias("TransferWise ID"),
            pl.lit(True).alias("_is_cash_withdrawal"),
        )
        .unique()
    )
    statements_with_transaction_history = (
        _add_currency_balances(statements, statement_periods)
        .join(
            fees_from_transaction_history,
            on=["TransferWise ID", "Currency"],
            how="left",
            maintain_order="left",
        )
        .join(
            counterparties_from_transaction_history,
            on=["TransferWise ID", "Currency"],
            how="left",
            maintain_order="left",
        )
        .join(cash_withdrawals, on="TransferWise ID", how="left", maintain_order="left")
    )
    # Each currency is one account, so money moved between its jars stays in it.
    is_move_between_jars = (
        pl.col("Transaction Details Type") == "CONVERSION"
    ) & pl.col("Exchange From").is_null()
    bank_type = pl.col("Transaction Details Type")
    type_or_type_in_id = (
        pl.when(bank_type == "UNKNOWN")
        .then(pl.col("TransferWise ID").str.extract(r"^([A-Z_]+)"))
        .otherwise(bank_type)
    )
    is_withdrawal = pl.col("Amount") < 0
    fee = pl.coalesce(
        pl.col("Total fees").replace(0, None),
        pl.when(is_withdrawal).then(pl.col("_history_fee").replace(0, None)),
    )
    return select_normalized_columns(
        statements_with_transaction_history,
        posting_date=pl.col("Date Time"),
        institution=pl.lit("Wise"),
        account=pl.col("Currency"),
        currency=pl.col("Currency"),
        amount=pl.when(~is_move_between_jars).then(pl.col("Amount")).otherwise(0),
        fee=fee,
        bank_balance=pl.col("_currency_balance"),
        transaction_type=pl.when("_is_cash_withdrawal")
        .then(pl.lit(TransactionType.CASH_WITHDRAWAL))
        .otherwise(
            translate_bank_type(type_or_type_in_id, _TYPES, source="Wise statements")
        ),
        bank_type=bank_type,
        counterparty=pl.coalesce("Payer Name", "Payee Name", "Merchant"),
        description=pl.col("Description"),
        counterparty_currency=pl.col("_counterparty_currency"),
        counterparty_amount=pl.col("_counterparty_amount"),
    )


# A currency's balance is the sum of its jars' balances.
def _add_currency_balances(
    statements: pl.LazyFrame, statement_periods: pl.LazyFrame
) -> pl.LazyFrame:
    jar = ["Currency", "Account"]
    is_first_row_of_jar = pl.int_range(pl.len()).over(jar) == 0
    opening_balance = pl.col("Running Balance") - pl.col("Amount")
    change_to_jar = pl.col("Running Balance") - pl.col("Running Balance").shift(1).over(
        jar
    ).fill_null(opening_balance)
    covered_by_every_jar = (
        statement_periods.group_by(jar)
        .agg(pl.col("From").min(), pl.col("To").max())
        .group_by("Currency")
        .agg(pl.col("From").max().alias("_from"), pl.col("To").min().alias("_to"))
    )
    is_covered = pl.col("Date Time").dt.date().is_between("_from", "_to")
    return (
        statements.sort("Date Time", maintain_order=True)
        .with_columns(
            pl.when(is_first_row_of_jar)
            .then(opening_balance)
            .otherwise(0)
            .alias("_opening"),
            change_to_jar.alias("_change"),
        )
        .with_columns(
            (
                pl.col("_opening").sum().over("Currency")
                + pl.col("_change").cum_sum().over("Currency")
            ).alias("_currency_balance")
        )
        .join(covered_by_every_jar, on="Currency", how="left", maintain_order="left")
        .with_columns(
            # After the last row at that moment, so both sides of a move are counted.
            pl.when(is_covered).then(
                pl.col("_currency_balance").last().over("Currency", "Date Time")
            )
        )
        .drop("_opening", "_change", "_from", "_to")
    )


def _normalize_direct_payments_and_top_ups(
    statements: pl.LazyFrame,
    statement_periods: pl.LazyFrame,
    transaction_history: pl.LazyFrame,
) -> pl.LazyFrame:
    payments_paid_by_another_bank = _select_dates_with_statements(
        transaction_history.filter(
            pl.col("Status") == "COMPLETED",
            pl.col("Direction") == "OUT",
            pl.col("Type") == TransactionType.BANK_TRANSFER,
        )
        .with_columns(
            pl.col("Source Currency").alias("Currency"),
            pl.lit(_DIRECT_PAYMENT_ACCOUNT).alias("Account"),
        )
        .join(
            statements, left_on="Statement ID", right_on="TransferWise ID", how="anti"
        ),
        statement_periods,
    )
    top_ups_converted_on_arrival = (
        transaction_history.filter(
            pl.col("Source Currency") != pl.col("Target Currency")
        )
        .with_columns(
            pl.col("Source Currency").alias("Currency"),
            pl.lit(_TOP_UP_ACCOUNT).alias("Account"),
            pl.lit(TransactionType.BANK_TRANSFER).alias("Type"),
            pl.lit("MONEY_ADDED").alias("Bank Type"),
        )
        .join(
            statements.filter(pl.col("Transaction Details Type") == "MONEY_ADDED"),
            left_on="Statement ID",
            right_on="TransferWise ID",
            how="semi",
        )
    )
    direct_payments_and_top_ups = pl.concat(
        [payments_paid_by_another_bank, top_ups_converted_on_arrival]
    )
    money_arriving = direct_payments_and_top_ups.with_columns(
        _AMOUNT_WITH_FEE.alias("Amount"),
        pl.lit(None, dtype=pl.Decimal(18, 2)).alias("Fee"),
        _AMOUNT_WITH_FEE.alias("Balance"),
        pl.col("Source Name").alias("Counterparty"),
    )
    money_leaving = direct_payments_and_top_ups.with_columns(
        (-_AMOUNT_WITH_FEE).alias("Amount"),
        pl.col("Source Fee Amount").alias("Fee"),
        pl.lit(0, dtype=pl.Decimal(18, 2)).alias("Balance"),
        pl.col("Target Name").alias("Counterparty"),
    )
    return select_normalized_columns(
        pl.concat([money_arriving, money_leaving], how="vertical_relaxed").sort(
            "Finished On", "ID", maintain_order=True
        ),
        posting_date=pl.col("Finished On"),
        institution=pl.lit("Wise"),
        account=pl.col("Account"),
        currency=pl.col("Currency"),
        amount=pl.col("Amount"),
        fee=pl.col("Fee"),
        bank_balance=pl.col("Balance"),
        transaction_type=pl.col("Type"),
        bank_type=pl.col("Bank Type"),
        counterparty=pl.col("Counterparty"),
        description=pl.col("Reference"),
    )


def _select_dates_with_statements(
    transactions: pl.LazyFrame, statement_periods: pl.LazyFrame
) -> pl.LazyFrame:
    return (
        _mark_dates_with_statements(transactions, statement_periods)
        .filter(pl.col("_has_statement"))
        .drop("_has_statement")
    )


def _normalize_dates_without_statements(
    statements: pl.LazyFrame,
    statement_periods: pl.LazyFrame,
    transaction_history: pl.LazyFrame,
) -> pl.LazyFrame:
    transactions_per_currency = _split_into_one_row_per_currency(
        _drop_moves_between_jars(_drop_refunded_payments(transaction_history))
    )
    transactions_not_in_statements = _select_dates_without_statements(
        transactions_per_currency, statement_periods
    ).join(
        statements,
        left_on=["Statement ID", "Currency"],
        right_on=["TransferWise ID", "Currency"],
        how="anti",
        maintain_order="left",
    )
    counterparty = (
        pl.when(pl.col("Direction") == "IN")
        .then("Source Name")
        .otherwise("Target Name")
    )
    return select_normalized_columns(
        transactions_not_in_statements,
        posting_date=pl.col("Finished On"),
        institution=pl.lit("Wise"),
        account=pl.col("Currency"),
        currency=pl.col("Currency"),
        amount=pl.col("Amount"),
        fee=pl.col("Fee"),
        bank_balance=pl.lit(None),
        transaction_type=pl.col("Type"),
        bank_type=pl.col("Bank Type"),
        counterparty=counterparty,
        description=pl.col("Reference"),
        counterparty_currency=_COUNTERPARTY_CURRENCY,
        counterparty_amount=_COUNTERPARTY_AMOUNT,
    )


def _split_into_one_row_per_currency(transactions: pl.LazyFrame) -> pl.LazyFrame:
    numbered_transactions = transactions.with_row_index("_transaction")
    money_leaving = numbered_transactions.filter(
        pl.col("Direction").is_in(["OUT", "NEUTRAL"])
    ).with_columns(
        pl.col("Source Currency").alias("Currency"),
        (-_AMOUNT_WITH_FEE).alias("Amount"),
        pl.col("Source Fee Amount").alias("Fee"),
    )
    money_arriving = numbered_transactions.filter(
        pl.col("Direction").is_in(["IN", "NEUTRAL"])
    ).with_columns(
        pl.col("Target Currency").alias("Currency"),
        pl.col("Target Amount (After Fees)").alias("Amount"),
        pl.lit(None, dtype=pl.Decimal(18, 2)).alias("Fee"),
    )
    return pl.concat([money_leaving, money_arriving]).sort(
        "_transaction", maintain_order=True
    )


def _drop_moves_between_jars(transactions: pl.LazyFrame) -> pl.LazyFrame:
    is_move_between_jars = (pl.col("Direction") == "NEUTRAL") & (
        pl.col("Source Currency") == pl.col("Target Currency")
    )
    return transactions.filter(~is_move_between_jars)


def _drop_refunded_payments(transactions: pl.LazyFrame) -> pl.LazyFrame:
    # Wise adds no row for the money coming back; only the payment's status changes.
    is_refunded_payment = (pl.col("Direction") == "OUT") & (
        pl.col("Status") == "REFUNDED"
    )
    return transactions.filter(~is_refunded_payment)


def _select_dates_without_statements(
    transactions: pl.LazyFrame, statement_periods: pl.LazyFrame
) -> pl.LazyFrame:
    return (
        _mark_dates_with_statements(transactions, statement_periods)
        .filter(~pl.col("_has_statement"))
        .drop("_has_statement")
    )


def _mark_dates_with_statements(
    transactions: pl.LazyFrame, statement_periods: pl.LazyFrame
) -> pl.LazyFrame:
    days_with_statements = (
        statement_periods.select("Currency", pl.date_ranges("From", "To").alias("_day"))
        .explode("_day")
        .unique()
        .with_columns(pl.lit(True).alias("_has_statement"))
    )
    return (
        transactions.with_columns(pl.col("Finished On").dt.date().alias("_day"))
        .join(
            days_with_statements,
            on=["Currency", "_day"],
            how="left",
            maintain_order="left",
        )
        .with_columns(pl.col("_has_statement").fill_null(False))
        .drop("_day")
    )


# --- Statements: every change to a balance ---


_STATEMENT_EXPORT_COLUMNS = [
    "TransferWise ID",
    "Date",
    "Date Time",
    "Amount",
    "Currency",
    "Description",
    "Payment Reference",
    "Running Balance",
    "Exchange From",
    "Exchange To",
    "Exchange Rate",
    "Payer Name",
    "Payee Name",
    "Payee Account Number",
    "Merchant",
    "Card Last Four Digits",
    "Card Holder Full Name",
    "Attachment",
    "Note",
    "Total fees",
    "Exchange To Amount",
    "Transaction Type",
    "Transaction Details Type",
]
_COLUMNS_IDENTIFYING_A_STATEMENT_ROW = [
    "Account",
    "TransferWise ID",
    "Date Time",
    "Amount",
    "Running Balance",
]
_STATEMENTS_SCHEMA = pl.Schema(
    {
        "Date Time": pl.Datetime(time_zone=_TIMEZONE),
        "Account": pl.String,
        "Currency": pl.String,
        "Amount": pl.Decimal(18, 2),
        "Total fees": pl.Decimal(18, 2),
        "Running Balance": pl.Decimal(18, 2),
        "TransferWise ID": pl.String,
        "Transaction Type": pl.String,
        "Transaction Details Type": pl.String,
        "Description": pl.String,
        "Payer Name": pl.String,
        "Payee Name": pl.String,
        "Merchant": pl.String,
        "Exchange From": pl.String,
    }
)
_STATEMENT_PERIODS_SCHEMA = pl.Schema(
    {"Account": pl.String, "Currency": pl.String, "From": pl.Date, "To": pl.Date}
)


def build_wise_statements_etl(folder: Path, *, loader: Loader) -> ETL:
    _stop_if_no_wise_files(folder)
    csv_paths = _find_statement_paths(folder)
    warn_about_unused_files(
        folder, used_paths=[*csv_paths, *_find_transaction_history_paths(folder)]
    )
    return ETL(
        extractors={
            str(path.relative_to(folder)): _build_wise_statement_csv_etl(path)
            for path in csv_paths
        },
        transformer=build_duplicate_transactions_merger(
            schema=_STATEMENTS_SCHEMA,
            columns_to_match=_COLUMNS_IDENTIFYING_A_STATEMENT_ROW,
            columns_to_sort_by=["Account", "Date Time"],
            date_column="Date Time",
        ),
        loader=loader,
    )


def _build_wise_statement_csv_etl(path: Path) -> ETL:
    return ETL(
        extractors={"statement": csv_reader(path)},
        transformer=_transform_wise_statement_csv,
        loader=return_only(),
    )


def _transform_wise_statement_csv(statement: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
    account, *_ = _parse_statement_file_name(statement.annotations["source_path"])
    lazy_frame_with_account = stop_if_columns_changed(
        statement.lazy_frame, expected_columns=_STATEMENT_EXPORT_COLUMNS
    ).with_columns(pl.lit(account).alias("Account"))
    lazy_frame_with_localized_dates = localize_dates_in_timezone(
        lazy_frame_with_account,
        columns=["Date Time"],
        date_format="%d-%m-%Y %H:%M:%S%.f",
        timezone=_TIMEZONE,
    )
    lazy_frame_with_numbers = lazy_frame_with_localized_dates.with_columns(
        pl.col("Amount", "Total fees", "Running Balance").cast(pl.Decimal(18, 2))
    )
    lazy_frame_with_fees_in_payments = _add_separate_fee_rows_to_their_payments(
        lazy_frame_with_numbers
    )
    lazy_frame_with_positions = number_entries_within_day(
        lazy_frame_with_fees_in_payments, date_column="Date Time", newest_first=True
    )
    lazy_frame_with_occurrences = number_repeated_rows(
        lazy_frame_with_positions,
        columns_to_match=_COLUMNS_IDENTIFYING_A_STATEMENT_ROW,
    )
    return AnnotatedLazyFrame(
        lazy_frame=lazy_frame_with_occurrences, annotations=statement.annotations
    )


def _add_separate_fee_rows_to_their_payments(
    statement: pl.LazyFrame,
) -> pl.LazyFrame:
    # With "show fees separately" ticked, a fee is the row right below its payment.
    is_fee = pl.col("TransferWise ID").str.starts_with("FEE-")
    fee_below = pl.when(
        pl.col("TransferWise ID").shift(-1) == "FEE-" + pl.col("TransferWise ID")
    ).then(pl.col("Amount").shift(-1))
    return statement.with_columns(
        (pl.col("Amount") + fee_below.fill_null(0)).cast(pl.Decimal(18, 2))
    ).filter(~is_fee)


def build_wise_statement_periods_etl(folder: Path, *, loader: Loader) -> ETL:
    return ETL(
        extractors={
            "no_statements": _build_statement_periods_reader([]),
            "statements": _build_statement_periods_reader(
                _find_statement_paths(folder)
            ),
        },
        transformer=stack(),
        loader=loader,
    )


def _build_statement_periods_reader(paths: list[Path]) -> Extractor:
    def extractor() -> AnnotatedLazyFrame:
        periods = [_parse_statement_file_name(path) for path in paths]
        return AnnotatedLazyFrame(
            lazy_frame=pl.LazyFrame(
                periods, schema=_STATEMENT_PERIODS_SCHEMA, orient="row"
            ),
            annotations={"source_paths": paths},
        )

    return extractor


def _parse_statement_file_name(path: Path) -> tuple[str, str, date, date]:
    account, currency, first_day, last_day = re.match(
        r"statement_(\d+)_([A-Z]{3})_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})", path.name
    ).groups()
    return (
        account,
        currency,
        date.fromisoformat(first_day),
        date.fromisoformat(last_day),
    )


def _find_statement_paths(folder: Path) -> list[Path]:
    return sorted(folder.rglob("statement_*.csv", case_sensitive=False))


# --- Transaction history: every payment and its fee, but no balances ---


_TRANSACTION_HISTORY_EXPORT_COLUMNS = [
    "ID",
    "Status",
    "Direction",
    "Created on",
    "Finished on",
    "Source fee amount",
    "Source fee currency",
    "Target fee amount",
    "Target fee currency",
    "Source name",
    "Source amount (after fees)",
    "Source currency",
    "Target name",
    "Target amount (after fees)",
    "Target currency",
    "Exchange rate",
    "Reference",
    "Batch",
    "Created by",
    "Category",
    "Note",
]
# Wise reuses an ID when one card payment draws on several currencies.
_COLUMNS_IDENTIFYING_A_TRANSACTION_HISTORY_ROW = ["ID", "Source Currency"]
_TRANSACTION_HISTORY_SCHEMA = pl.Schema(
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


def build_wise_transaction_history_etl(folder: Path, *, loader: Loader) -> ETL:
    _stop_if_no_wise_files(folder)
    csv_paths = _find_transaction_history_paths(folder)
    return ETL(
        extractors={
            str(path.relative_to(folder)): _build_wise_transaction_history_csv_etl(path)
            for path in csv_paths
        },
        transformer=build_duplicate_transactions_merger(
            schema=_TRANSACTION_HISTORY_SCHEMA,
            columns_to_match=_COLUMNS_IDENTIFYING_A_TRANSACTION_HISTORY_ROW,
            columns_to_sort_by=["Finished On"],
            date_column="Finished On",
        ),
        loader=loader,
    )


def _build_wise_transaction_history_csv_etl(path: Path) -> ETL:
    return ETL(
        extractors={"transaction_history": csv_reader(path)},
        transformer=_transform_wise_transaction_history_csv,
        loader=return_only(),
    )


def _transform_wise_transaction_history_csv(
    transaction_history: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    file_name = transaction_history.annotations["source_path"].name
    known_statuses = ["COMPLETED", "REFUNDED", "CANCELLED"]
    status = validate(
        pl.col("Status"),
        is_problem=~pl.col("Status").is_in(known_statuses, nulls_equal=True),
        message=f"[{file_name}] unknown Status",
        category=InvalidDataError,
        details=["Status"],
    )
    direction = validate(
        pl.col("Direction"),
        is_problem=~pl.col("Direction").is_in(
            ["IN", "OUT", "NEUTRAL"], nulls_equal=True
        ),
        message=f"[{file_name}] unknown Direction",
        category=InvalidDataError,
        details=["Direction"],
    )
    settled_transactions = (
        stop_if_columns_changed(
            transaction_history.lazy_frame,
            expected_columns=_TRANSACTION_HISTORY_EXPORT_COLUMNS,
        )
        .filter(status.is_in(["COMPLETED", "REFUNDED"]))
        .with_columns(direction)
        .drop("Batch", "Target fee amount", "Target fee currency")
    )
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
        lazy_frame_with_positions,
        columns_to_match=_COLUMNS_IDENTIFYING_A_TRANSACTION_HISTORY_ROW,
    )
    return AnnotatedLazyFrame(
        lazy_frame=lazy_frame_with_occurrences,
        annotations=transaction_history.annotations,
    )


def _find_transaction_history_paths(folder: Path) -> list[Path]:
    return sorted(folder.rglob("*transaction-history*.csv", case_sensitive=False))


def _stop_if_no_wise_files(folder: Path) -> None:
    has_files = _find_statement_paths(folder) or _find_transaction_history_paths(folder)
    if not has_files:
        raise FileNotFoundError(
            f"No Wise statement or transaction history CSV files in {folder}"
        )
