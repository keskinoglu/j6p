from dataclasses import dataclass
from datetime import timedelta

import polars as pl

from j6p.validation import InvalidDataError, LikelyInternalTransfer, validate


@dataclass(frozen=True)
class InternalTransferKey:
    exact: dict[str, pl.Expr]
    fuzzy: str
    fuzzy_tolerance: timedelta


def match_internal_transfers(
    ledger: pl.LazyFrame, key: InternalTransferKey
) -> pl.LazyFrame:
    numbered_rows = ledger.with_row_index("_row").cache()
    pairs = _choose_pairs(_find_candidates(numbered_rows, key), key)
    # One reader of the pairs: each extra one makes Polars plan the whole ledger again.
    pair_id_of_each_row = pairs.select(
        pl.concat_list("_row_out", "_row_in").alias("_row"),
        "Internal Counterparty Pair ID",
    ).explode("_row")
    return (
        numbered_rows.join(
            pair_id_of_each_row, on="_row", how="left", maintain_order="left"
        )
        .with_columns(
            pl.when(pl.col("Internal Counterparty Pair ID").is_not_null())
            .then(pl.lit("Internal"))
            .otherwise("Transfer")
            .alias("Transfer")
        )
        .drop("_row")
    )


def _find_candidates(
    numbered_rows: pl.LazyFrame, key: InternalTransferKey
) -> pl.LazyFrame:
    # Grouped by the exact columns, so the ledger is read once: a join with itself would
    # make Polars plan the whole ledger twice.
    columns = list(
        dict.fromkeys(
            ["_row", "Institution", "Account", "Amount", "Transfer"]
            + [*key.exact, key.fuzzy]
        )
    )
    amount = pl.element().struct.field("Amount")
    rows_with_same_key = (
        numbered_rows.filter(
            pl.col("Amount") != 0, pl.col("Transfer").fill_null("") != "Adjustment"
        )
        .with_columns(**key.exact)
        .group_by(list(key.exact))
        .agg(pl.struct(columns).alias("_rows"))
    )
    return (
        rows_with_same_key.select(
            pl.col("_rows").list.filter(amount < 0).alias("_out"),
            pl.col("_rows").list.filter(amount > 0).alias("_in"),
        )
        .explode("_out")
        .explode("_in")
        .select(
            pl.col("_out").name.suffix_fields("_out"),
            pl.col("_in").name.suffix_fields("_in"),
        )
        .unnest("_out", "_in")
        .filter(
            (pl.col(f"{key.fuzzy}_out") - pl.col(f"{key.fuzzy}_in")).abs()
            <= key.fuzzy_tolerance,
            (pl.col("Institution_out") != pl.col("Institution_in"))
            | (pl.col("Account_out") != pl.col("Account_in")),
        )
    )


def _choose_pairs(candidates: pl.LazyFrame, key: InternalTransferKey) -> pl.LazyFrame:
    is_internal_out = (pl.col("Transfer_out") == "Internal").fill_null(False)
    is_internal_in = (pl.col("Transfer_in") == "Internal").fill_null(False)
    has_internal_side = is_internal_out | is_internal_in
    candidates_of_out = pl.len().over("_row_out")
    candidates_of_in = pl.len().over("_row_in")
    internal_candidates_of_out = is_internal_in.sum().over("_row_out")
    internal_candidates_of_in = is_internal_out.sum().over("_row_in")
    is_taken_by_out = (candidates_of_out == 1) | (
        is_internal_in & (internal_candidates_of_out == 1)
    )
    is_taken_by_in = (candidates_of_in == 1) | (
        is_internal_out & (internal_candidates_of_in == 1)
    )
    is_unclear = has_internal_side & (
        ((candidates_of_out > 1) & (internal_candidates_of_out != 1))
        | ((candidates_of_in > 1) & (internal_candidates_of_in != 1))
    )
    details = [
        pl.col(f"{key.fuzzy}_out").alias(f"{key.fuzzy} out"),
        pl.col("Institution_out").alias("From"),
        pl.col(f"{key.fuzzy}_in").alias(f"{key.fuzzy} in"),
        pl.col("Institution_in").alias("To"),
        *[pl.col(f"{column}_out").alias(column) for column in key.exact],
    ]
    is_pair = validate(
        validate(
            has_internal_side & is_taken_by_out & is_taken_by_in,
            is_problem=is_unclear,
            message="several rows could be the counterparty of these transfers",
            category=InvalidDataError,
            details=details,
        ),
        is_problem=~has_internal_side,
        message="likely internal transfers, neither side marked Internal",
        category=LikelyInternalTransfer,
        details=details,
    )
    # The checks are in the filter, so Polars runs them on every candidate.
    return (
        candidates.filter(is_pair)
        .sort("_row_out")
        .with_row_index("Internal Counterparty Pair ID", offset=1)
        .select("_row_out", "_row_in", "Internal Counterparty Pair ID")
    )
