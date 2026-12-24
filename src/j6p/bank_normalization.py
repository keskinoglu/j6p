from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path

import polars as pl

from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Extractor, Loader, Transformer
from j6p.data_pipeline.extractors import csv_reader
from j6p.data_pipeline.loaders import return_only
from j6p.data_pipeline.validation import InvalidDataError, MissingData, validate
from j6p.validation_categories import BalanceGap, UnknownType

# --- All steps combined ---


def build_normalized_bank_etl(
    bank_data: Mapping[str, Extractor],
    *,
    normalizer: Transformer,
    known_balances: ETL,
    internal_counterparties: Extractor,
    loader: Loader,
) -> ETL:
    normalized_transactions = ETL(
        extractors=bank_data,
        transformer=normalizer,
        loader=return_only(),
    )
    transactions_with_balances = ETL(
        extractors={
            "normalized_transactions": normalized_transactions,
            "known_balances": known_balances,
        },
        transformer=build_balance_filler(),
        loader=return_only(),
    )
    return ETL(
        extractors={
            "transactions_with_balances": transactions_with_balances,
            "internal_counterparties": internal_counterparties,
        },
        transformer=mark_internal_transfers,
        loader=loader,
    )


# --- Columns every bank has ---


class TransactionType(StrEnum):
    BANK_TRANSFER = "Bank transfer"  # the sender sends it
    DIRECT_DEBIT = "Direct debit"  # the receiver takes it, with permission
    CARD_PAYMENT = "Card payment"  # also refunds and disputes
    CASH_WITHDRAWAL = "Cash withdrawal"
    DEPOSIT = "Deposit"  # cash or a check handed in
    INTEREST = "Interest"
    CURRENCY_CONVERSION = "Currency conversion"
    FEE = "Fee"


def select_normalized_columns(
    transactions: pl.LazyFrame,
    *,
    posting_date: pl.Expr,
    institution: pl.Expr,
    account: pl.Expr,
    currency: pl.Expr,
    amount: pl.Expr,
    fee: pl.Expr,
    bank_balance: pl.Expr,
    transaction_type: pl.Expr,
    bank_type: pl.Expr,
    counterparty: pl.Expr,
    description: pl.Expr,
    counterparty_currency: pl.Expr = pl.lit(None),
    counterparty_amount: pl.Expr = pl.lit(None),
) -> pl.LazyFrame:
    fee_charged = fee.fill_null(0)
    amount_without_fee = (
        pl.when(amount > 0).then(amount + fee_charged).otherwise(-amount - fee_charged)
    )
    return transactions.select(
        posting_date.alias("Posting Date"),
        institution.alias("Institution"),
        account.cast(pl.String).alias("Account"),
        currency.alias("Currency"),
        amount.cast(pl.Decimal(18, 2)).alias("Amount"),
        fee.cast(pl.Decimal(18, 2)).alias("Fee"),
        bank_balance.cast(pl.Decimal(18, 2)).alias("Balance"),
        transaction_type.cast(pl.String).alias("Type"),
        bank_type.cast(pl.String).alias("Bank Type"),
        counterparty.alias("Counterparty"),
        description.alias("Description"),
        pl.coalesce(counterparty_currency, currency).alias("Counterparty Currency"),
        pl.coalesce(counterparty_amount, amount_without_fee)
        .cast(pl.Decimal(18, 2))
        .alias("Counterparty Amount"),
    )


def find_type_at_start(
    text: pl.Expr, translations: Mapping[str, TransactionType]
) -> pl.Expr:
    # Without a known type, the whole text is kept, so it is reported as unknown.
    return pl.coalesce(text.str.extract(rf"^({'|'.join(translations)})\b"), text)


def translate_bank_type(
    bank_type: pl.Expr,
    translations: Mapping[str, TransactionType],
    *,
    source: str,
) -> pl.Expr:
    return validate(
        bank_type,
        is_problem=~bank_type.is_in(list(translations), nulls_equal=True),
        message=f"[{source}] unknown type",
        category=UnknownType,
        details=[bank_type.alias("Bank Type")],
    ).replace(translations)


# --- Balances ---


_PIPELINE_ADJUSTMENT = "pipeline_adjustment"
_BALANCE_IDENTIFIERS = ["Institution", "Account", "Currency"]
_MONEY = pl.Decimal(18, 2)
_KNOWN_BALANCE_DETAILS = ["Line", "Date", "Institution", "Account", "Currency"]
_COLUMNS_LEFT_TO_RIGHT = [
    "Posting Date",
    *_BALANCE_IDENTIFIERS,
    "Amount",
    "Fee",
    "Balance",
    "Balance Source",
    "Type",
    "Bank Type",
    "Counterparty",
    "Description",
    "Counterparty Currency",
    "Counterparty Amount",
]


def build_balance_filler() -> Transformer:
    def transformer(
        normalized_transactions: AnnotatedLazyFrame, known_balances: AnnotatedLazyFrame
    ) -> AnnotatedLazyFrame:
        transaction_rows = normalized_transactions.lazy_frame.cache()
        known_balance_rows = _reshape_known_balances_as_end_of_day_rows(
            known_balances.lazy_frame, transaction_rows
        )
        rows_with_balances = _count_balances_from_newest_to_oldest(
            transaction_rows, known_balance_rows
        ).cache()
        gaps = rows_with_balances.filter(pl.col("_missing_amount") != 0)
        transactions_and_adjustments = pl.concat(
            [
                rows_with_balances.filter(~pl.col("_is_known_balance")),
                _build_adjustments(gaps),
            ]
        ).sort("_row", maintain_order=True)
        newest_first = transactions_and_adjustments.reverse()
        return AnnotatedLazyFrame(
            lazy_frame=newest_first.select(_COLUMNS_LEFT_TO_RIGHT),
            annotations={
                "children": {
                    "normalized_transactions": normalized_transactions.annotations,
                    "known_balances": known_balances.annotations,
                }
            },
        )

    return transformer


def _reshape_known_balances_as_end_of_day_rows(
    known_balances: pl.LazyFrame, transactions: pl.LazyFrame
) -> pl.LazyFrame:
    accounts_without_bank_balances = (
        transactions.group_by(_BALANCE_IDENTIFIERS)
        .agg(pl.col("Balance").is_null().all().alias("_has_no_bank_balances"))
        .filter("_has_no_bank_balances")
    )
    end_of_day = (
        pl.col("Date")
        .dt.combine(pl.time(23, 59, 59))
        .dt.replace_time_zone(transactions.collect_schema()["Posting Date"].time_zone)
    )
    return (
        _fill_in_account_if_currency_has_only_one(
            _compare_with_calculated_balances(known_balances, transactions),
            transactions,
        )
        .join(
            accounts_without_bank_balances,
            on=_BALANCE_IDENTIFIERS,
            how="left",
            nulls_equal=True,
        )
        # With the checks in the filter, Polars runs them even when no row is kept.
        .filter(
            pl.col("_is_checked") & pl.col("_has_no_bank_balances").fill_null(False)
        )
        .select(
            end_of_day.alias("Posting Date"),
            *_BALANCE_IDENTIFIERS,
            pl.lit(0).cast(_MONEY).alias("Amount"),
            "Balance",
        )
    )


def _compare_with_calculated_balances(
    known_balances: pl.LazyFrame, transactions: pl.LazyFrame
) -> pl.LazyFrame:
    # A known balance without an account is the total of all accounts in that currency.
    is_same_account = (pl.col("Currency") == pl.col("_bank_currency")) & (
        pl.col("Account").is_null() | (pl.col("Account") == pl.col("_bank_account"))
    )
    is_calculated_balance_on_or_before = pl.col("_calculated_balance").is_not_null() & (
        pl.col("_bank_date") <= pl.col("Date")
    )
    total_so_far = pl.col("Amount").cum_sum()
    calculated_balance = (
        total_so_far + (pl.col("Balance") - total_so_far).forward_fill()
    ).over(_BALANCE_IDENTIFIERS)
    numbered_known_balances = known_balances.with_row_index("_known_balance")
    # Joined on the institution only, so an unknown account or currency still finds
    # its bank. A typo in Institution isn't caught: it finds no bank at all.
    calculated_balances = (
        numbered_known_balances.join(
            transactions.sort("Posting Date", maintain_order=True).select(
                "Institution",
                pl.col("Currency").alias("_bank_currency"),
                pl.col("Account").alias("_bank_account"),
                pl.col("Posting Date").dt.date().alias("_bank_date"),
                calculated_balance.alias("_calculated_balance"),
            ),
            on="Institution",
            maintain_order="right",
        )
        .group_by(
            "_known_balance", "_bank_currency", "_bank_account", maintain_order=True
        )
        .agg(
            is_same_account.first().alias("_is_same_account"),
            pl.col("_calculated_balance")
            .filter(is_calculated_balance_on_or_before)
            .last(),
        )
        .group_by("_known_balance")
        .agg(
            pl.col("_is_same_account").any(),
            pl.col("_calculated_balance").filter("_is_same_account").sum(),
            pl.col("_calculated_balance")
            .filter("_is_same_account")
            .is_not_null()
            .any()
            .alias("_has_calculated_balance"),
        )
    )
    return (
        numbered_known_balances.join(
            calculated_balances, on="_known_balance", how="left"
        )
        .with_columns(
            validate(
                pl.lit(True),
                is_problem=~pl.col("_is_same_account"),
                message="[known_balances.csv] unknown account or currency",
                category=InvalidDataError,
                details=_KNOWN_BALANCE_DETAILS,
            ).alias("_is_checked")
        )
        .with_columns(
            validate(
                pl.col("_is_checked"),
                is_problem=pl.col("_has_calculated_balance")
                & (pl.col("Balance") != pl.col("_calculated_balance")),
                message="[known_balances.csv] balance differs from the "
                "calculated balance",
                category=InvalidDataError,
                details=[
                    "Date",
                    "Institution",
                    "Account",
                    "Currency",
                    pl.col("Balance").alias("Known Balance"),
                    pl.col("_calculated_balance").alias("Balance"),
                ],
            )
        )
        .drop(
            "_known_balance",
            "_is_same_account",
            "_calculated_balance",
            "_has_calculated_balance",
        )
    )


def _fill_in_account_if_currency_has_only_one(
    known_balances: pl.LazyFrame, transactions: pl.LazyFrame
) -> pl.LazyFrame:
    only_accounts = (
        transactions.group_by("Institution", "Currency")
        .agg(
            pl.col("Account").first().alias("_only_account"),
            pl.col("Account").n_unique().alias("_number_of_accounts"),
        )
        .filter(pl.col("_number_of_accounts") == 1)
        .drop("_number_of_accounts")
    )
    return known_balances.join(
        only_accounts, on=["Institution", "Currency"], how="left"
    ).with_columns(pl.coalesce("Account", "_only_account").alias("Account"))


def _count_balances_from_newest_to_oldest(
    transactions: pl.LazyFrame, known_balances: pl.LazyFrame
) -> pl.LazyFrame:
    rows = (
        pl.concat(
            [
                transactions.with_columns(pl.lit(False).alias("_is_known_balance")),
                known_balances.with_columns(pl.lit(True).alias("_is_known_balance")),
            ],
            how="diagonal",
        )
        .sort("Posting Date", "_is_known_balance", maintain_order=True)
        .with_row_index("_row")
    )

    # A source document balance comes from the bank's files or known_balances.csv.
    # Adding up the amounts gives every balance except for a constant: whatever was
    # in the account before the first transaction. Each source document balance reveals
    # it, and two that reveal different constants have a gap between them.
    total_so_far = pl.col("Amount").cum_sum().over(_BALANCE_IDENTIFIERS)
    starting_balance = pl.col("Balance") - total_so_far
    starting_balance_of_next_source_document = starting_balance.backward_fill().over(
        _BALANCE_IDENTIFIERS
    )
    starting_balance_of_previous_source_document = starting_balance.forward_fill().over(
        _BALANCE_IDENTIFIERS
    )
    counted_balance = total_so_far + pl.coalesce(
        starting_balance_of_next_source_document,
        starting_balance_of_previous_source_document,
        pl.lit(0),
    )
    missing_amount = (
        starting_balance.backward_fill().shift(-1).over(_BALANCE_IDENTIFIERS)
        - starting_balance
    )
    # Between two source document balances a counted one is checked by both; beyond
    # them, not.
    is_from_source_document = pl.col("Balance").is_not_null()
    has_source_document_balance_before = (
        is_from_source_document.cum_sum().over(_BALANCE_IDENTIFIERS) > 0
    )
    has_source_document_balance_after = (
        is_from_source_document.cum_sum(reverse=True).over(_BALANCE_IDENTIFIERS) > 0
    )
    return rows.with_columns(
        counted_balance.cast(_MONEY).alias("Balance"),
        pl.when(is_from_source_document)
        .then(pl.lit("source_document"))
        .when(has_source_document_balance_before & has_source_document_balance_after)
        .then(pl.lit("interpolated"))
        .when(has_source_document_balance_before | has_source_document_balance_after)
        .then(pl.lit("extrapolated"))
        .otherwise(pl.lit("counted_from_0"))
        .alias("Balance Source"),
        missing_amount.fill_null(0).cast(_MONEY).alias("_missing_amount"),
    ).with_columns(
        validate(
            pl.col("Balance"),
            is_problem=pl.col("Balance Source") == "counted_from_0",
            message="no known balance; counted from 0",
            category=MissingData,
            details=["Institution", "Account", "Currency"],
        )
    )


def _build_adjustments(gaps: pl.LazyFrame) -> pl.LazyFrame:
    return gaps.with_columns(
        pl.col("_missing_amount").alias("Amount"),
        (pl.col("Balance") + pl.col("_missing_amount")).cast(_MONEY).alias("Balance"),
        validate(
            pl.lit(_PIPELINE_ADJUSTMENT),
            is_problem=pl.lit(True),
            message="balance inconsistencies found; "
            f"{_PIPELINE_ADJUSTMENT} needed after these days",
            category=BalanceGap,
            details=["Posting Date", "Institution", "Account", "Currency"],
        ).alias("Balance Source"),
        pl.lit(None, dtype=_MONEY).alias("Fee"),
        pl.lit(None, dtype=pl.String).alias("Type"),
        pl.lit(None, dtype=pl.String).alias("Bank Type"),
        pl.lit(None, dtype=pl.String).alias("Counterparty"),
        pl.lit(None, dtype=pl.String).alias("Description"),
        pl.lit(None, dtype=pl.String).alias("Counterparty Currency"),
        pl.lit(None, dtype=_MONEY).alias("Counterparty Amount"),
    )


def build_known_balances_etl(path: Path) -> ETL:
    return ETL(
        extractors={"known_balances": csv_reader(path)},
        transformer=_parse_known_balances,
        loader=return_only(),
    )


def _parse_known_balances(known_balances: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
    is_comment = pl.col("Date").str.starts_with("#").fill_null(False)
    is_blank = pl.all_horizontal(pl.all().exclude("Line").is_null())
    is_missing_a_value = pl.any_horizontal(
        pl.col("Date", "Institution", "Currency", "Balance").is_null()
    )
    parsed_known_balances = (
        known_balances.lazy_frame.with_row_index("Line", offset=2)
        .filter(~is_comment & ~is_blank)
        .with_columns(
            validate(
                pl.col("Date"),
                is_problem=is_missing_a_value,
                message="[known_balances.csv] missing value",
                category=InvalidDataError,
                details=_KNOWN_BALANCE_DETAILS,
            ).str.to_date("%Y-%m-%d"),
            pl.col("Balance").cast(_MONEY),
        )
    )
    return AnnotatedLazyFrame(
        lazy_frame=parsed_known_balances, annotations=known_balances.annotations
    )


# --- Internal transfers ---


_WITHDRAWALS_ONLY_PREFIX = "OUT:"
_DEPOSITS_ONLY_PREFIX = "IN:"
_BANK_TYPES_FOR_OWN_MOVES = {
    "Wise": ["CONVERSION", "MONEY_ADDED", "BALANCE_TRANSACTION"],
}


def mark_internal_transfers(
    transactions_with_balances: AnnotatedLazyFrame,
    internal_counterparties: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    numbered_transactions = transactions_with_balances.lazy_frame.with_row_index(
        "_row"
    ).cache()
    transactions_in_list = _select_transactions_with_a_name_in_list(
        numbered_transactions, _parse_names(internal_counterparties.lazy_frame)
    )
    transfer = (
        pl.when(pl.col("Balance Source") == _PIPELINE_ADJUSTMENT)
        .then(pl.lit("Adjustment"))
        .when(_is_own_move() | pl.col("_is_in_list").is_not_null())
        .then(pl.lit("Internal"))
    )
    transactions_with_transfer = (
        numbered_transactions.join(
            transactions_in_list, on="_row", how="left", maintain_order="left"
        )
        .with_columns(transfer.alias("Transfer"))
        .drop("_row", "_is_in_list")
    )
    return AnnotatedLazyFrame(
        lazy_frame=transactions_with_transfer,
        annotations={
            "children": {
                "transactions_with_balances": transactions_with_balances.annotations,
                "internal_counterparties": internal_counterparties.annotations,
            }
        },
    )


def _select_transactions_with_a_name_in_list(
    numbered_transactions: pl.LazyFrame, names: pl.LazyFrame
) -> pl.LazyFrame:
    contains_name = (
        pl.col("Counterparty")
        .str.to_lowercase()
        .str.contains(pl.col("_name").str.to_lowercase(), literal=True)
    )
    has_right_direction = (
        pl.when("_is_for_withdrawals")
        .then(pl.col("Amount") < 0)
        .when("_is_for_deposits")
        .then(pl.col("Amount") > 0)
        .otherwise(True)
    )
    return (
        numbered_transactions.select("_row", "Counterparty", "Amount")
        .join(names, how="cross")
        .filter(contains_name & has_right_direction)
        .select("_row", pl.lit(True).alias("_is_in_list"))
        .unique("_row")
    )


def _parse_names(internal_counterparties: pl.LazyFrame) -> pl.LazyFrame:
    line = pl.col("line").str.strip_chars()
    is_for_withdrawals = line.str.starts_with(_WITHDRAWALS_ONLY_PREFIX)
    is_for_deposits = line.str.starts_with(_DEPOSITS_ONLY_PREFIX)
    name = (
        pl.when(is_for_withdrawals)
        .then(line.str.strip_prefix(_WITHDRAWALS_ONLY_PREFIX))
        .when(is_for_deposits)
        .then(line.str.strip_prefix(_DEPOSITS_ONLY_PREFIX))
        .otherwise(line)
        .str.strip_chars()
    )
    # An empty name would match every transaction.
    return internal_counterparties.filter(
        (name != "") & ~line.str.starts_with("#")
    ).select(
        name.alias("_name"),
        is_for_withdrawals.alias("_is_for_withdrawals"),
        is_for_deposits.alias("_is_for_deposits"),
    )


def _is_own_move() -> pl.Expr:
    return pl.any_horizontal(
        (pl.col("Institution") == institution) & pl.col("Bank Type").is_in(types)
        for institution, types in _BANK_TYPES_FOR_OWN_MOVES.items()
    ).fill_null(False)
