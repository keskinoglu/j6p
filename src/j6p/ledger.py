from pathlib import Path

import polars as pl

from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Loader, Transformer
from j6p.data_pipeline.extractors import txt_reader
from j6p.data_pipeline.loaders import return_only
from j6p.data_pipeline.transformers import stack

_WITHDRAWALS_ONLY_PREFIX = "OUT:"
_DEPOSITS_ONLY_PREFIX = "IN:"


def build_ledger_etl(
    *,
    schwab_checking: ETL,
    citi_checking: ETL,
    ing_de_checking: ETL,
    wise_transactions: ETL,
    internal_counterparties_path: Path,
    loader: Loader,
) -> ETL:
    ledger_entries = ETL(
        extractors={
            "Schwab": _build_ledger_entries_etl(
                schwab_checking, _reshape_schwab_as_ledger_entries
            ),
            "Citi": _build_ledger_entries_etl(
                citi_checking, _reshape_citi_as_ledger_entries
            ),
            "ING": _build_ledger_entries_etl(
                ing_de_checking, _reshape_ing_de_as_ledger_entries
            ),
            "Wise": _build_ledger_entries_etl(
                wise_transactions, _reshape_wise_as_ledger_entries
            ),
        },
        transformer=stack(),
        loader=return_only(),
    )
    return ETL(
        extractors={
            "ledger_entries": ledger_entries,
            "internal_counterparties": txt_reader(internal_counterparties_path),
        },
        transformer=_mark_internal_transfers,
        loader=loader,
    )


def _build_ledger_entries_etl(transactions: ETL, transformer: Transformer) -> ETL:
    return ETL(
        extractors={"transactions": transactions},
        transformer=transformer,
        loader=return_only(),
    )


def _reshape_schwab_as_ledger_entries(
    transactions: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    # TODO: warn about deposits and withdrawals without statement text; the exports
    # don't say who the other side is, so they are marked External for now.
    description_with_statement_text = pl.concat_str(
        "Description",
        "Statement Description",
        "Statement Details",
        separator=" ",
        ignore_nulls=True,
    )
    ledger_entries = _select_ledger_entry_columns(
        transactions.lazy_frame,
        posting_date=pl.col("Posting Date"),
        institution=pl.lit("Schwab"),
        account=pl.col("Account"),
        currency=pl.lit("USD"),
        amount=pl.col("Deposit (USD)").fill_null(0)
        - pl.col("Withdrawal (USD)").fill_null(0),
        counterparty=description_with_statement_text,
        description=pl.col("Description"),
    )
    return AnnotatedLazyFrame(
        lazy_frame=ledger_entries, annotations=transactions.annotations
    )


def _reshape_citi_as_ledger_entries(
    transactions: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    ledger_entries = _select_ledger_entry_columns(
        transactions.lazy_frame,
        posting_date=pl.col("Posting Date"),
        institution=pl.lit("Citi"),
        account=pl.col("Account"),
        currency=pl.lit("USD"),
        # Citi already writes debits as negative amounts.
        amount=pl.col("Credit (USD)").fill_null(0) + pl.col("Debit (USD)").fill_null(0),
        counterparty=pl.col("Description"),
        description=pl.col("Description"),
    )
    return AnnotatedLazyFrame(
        lazy_frame=ledger_entries, annotations=transactions.annotations
    )


def _reshape_ing_de_as_ledger_entries(
    transactions: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    ledger_entries = _select_ledger_entry_columns(
        transactions.lazy_frame,
        posting_date=pl.col("Posting Date"),
        institution=pl.lit("ING"),
        account=pl.col("Account"),
        currency=pl.lit("EUR"),
        amount=pl.col("Amount (EUR)"),
        counterparty=pl.col("Payer/Payee"),
        description=pl.col("Description"),
    )
    return AnnotatedLazyFrame(
        lazy_frame=ledger_entries, annotations=transactions.annotations
    )


def _reshape_wise_as_ledger_entries(
    transactions: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    transactions_without_refunded_payments = _drop_refunded_payments(
        transactions.lazy_frame
    )
    transactions_without_moves_between_jars = _drop_moves_between_jars(
        transactions_without_refunded_payments
    )
    transactions_per_currency = _split_into_one_row_per_currency(
        transactions_without_moves_between_jars
    )
    other_side = (
        pl.when(pl.col("Direction") == "IN")
        .then("Source Name")
        .otherwise("Target Name")
    )
    ledger_entries = _select_ledger_entry_columns(
        transactions_per_currency,
        posting_date=pl.col("Finished On"),
        institution=pl.lit("Wise"),
        account=pl.lit(None),
        currency=pl.col("Currency"),
        amount=pl.col("Amount"),
        counterparty=other_side,
        description=pl.col("Reference"),
    )
    return AnnotatedLazyFrame(
        lazy_frame=ledger_entries, annotations=transactions.annotations
    )


def _drop_refunded_payments(transactions: pl.LazyFrame) -> pl.LazyFrame:
    # Wise adds no row for the money coming back; only the payment's status changes.
    is_refunded_payment = (pl.col("Direction") == "OUT") & (
        pl.col("Status") == "REFUNDED"
    )
    return transactions.filter(~is_refunded_payment)


def _drop_moves_between_jars(transactions: pl.LazyFrame) -> pl.LazyFrame:
    is_move_between_jars = (pl.col("Direction") == "NEUTRAL") & (
        pl.col("Source Currency") == pl.col("Target Currency")
    )
    return transactions.filter(~is_move_between_jars)


def _split_into_one_row_per_currency(transactions: pl.LazyFrame) -> pl.LazyFrame:
    amount_with_fee = pl.col("Source Amount (After Fees)") + pl.col(
        "Source Fee Amount"
    ).fill_null(0)
    money_leaving = transactions.filter(
        pl.col("Direction").is_in(["OUT", "NEUTRAL"])
    ).with_columns(
        pl.col("Source Currency").alias("Currency"),
        (-amount_with_fee).alias("Amount"),
    )
    money_arriving = transactions.filter(
        pl.col("Direction").is_in(["IN", "NEUTRAL"])
    ).with_columns(
        pl.col("Target Currency").alias("Currency"),
        pl.col("Target Amount (After Fees)").alias("Amount"),
    )
    return pl.concat([money_leaving, money_arriving])


def _select_ledger_entry_columns(
    transactions: pl.LazyFrame,
    *,
    posting_date: pl.Expr,
    institution: pl.Expr,
    account: pl.Expr,
    currency: pl.Expr,
    amount: pl.Expr,
    counterparty: pl.Expr,
    description: pl.Expr,
) -> pl.LazyFrame:
    return transactions.select(
        posting_date.dt.convert_time_zone("UTC").alias("Posting Date"),
        institution.alias("Institution"),
        account.cast(pl.String).alias("Account"),
        currency.alias("Currency"),
        amount.cast(pl.Decimal(18, 2)).alias("Amount"),
        counterparty.alias("Counterparty"),
        description.alias("Description"),
    )


def _mark_internal_transfers(
    ledger_entries: AnnotatedLazyFrame, internal_counterparties: AnnotatedLazyFrame
) -> AnnotatedLazyFrame:
    names = _collect_names(internal_counterparties.lazy_frame)
    names_for_both_directions = [
        name
        for name in names
        if not name.startswith((_WITHDRAWALS_ONLY_PREFIX, _DEPOSITS_ONLY_PREFIX))
    ]
    is_withdrawal = pl.col("Amount") < 0
    is_deposit = pl.col("Amount") > 0
    is_internal = (
        _contains_any_name(names_for_both_directions)
        | (
            is_withdrawal
            & _contains_any_name(
                _select_names_with_prefix(names, _WITHDRAWALS_ONLY_PREFIX)
            )
        )
        | (
            is_deposit
            & _contains_any_name(
                _select_names_with_prefix(names, _DEPOSITS_ONLY_PREFIX)
            )
        )
    )
    transfer = (
        pl.when(is_internal).then(pl.lit("Internal")).otherwise(pl.lit("External"))
    )
    ledger = ledger_entries.lazy_frame.with_columns(transfer.alias("Transfer")).sort(
        "Posting Date", maintain_order=True
    )
    return AnnotatedLazyFrame(
        lazy_frame=ledger,
        annotations={
            "children": {
                "ledger_entries": ledger_entries.annotations,
                "internal_counterparties": internal_counterparties.annotations,
            }
        },
    )


def _select_names_with_prefix(names: list[str], prefix: str) -> list[str]:
    return [
        name.removeprefix(prefix).strip() for name in names if name.startswith(prefix)
    ]


def _contains_any_name(names: list[str]) -> pl.Expr:
    # Polars can't tell that an empty list would hold strings.
    typed_names = pl.lit(names, dtype=pl.List(pl.String))
    return pl.col("Counterparty").str.contains_any(
        typed_names, ascii_case_insensitive=True
    )


def _collect_names(internal_counterparties: pl.LazyFrame) -> list[str]:
    name = pl.col("line").str.strip_chars()
    # An empty name would match every transaction.
    return (
        internal_counterparties.select(name)
        .filter((name != "") & ~name.str.starts_with("#"))
        .collect()
        .get_column("line")
        .to_list()
    )
