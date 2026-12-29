from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import polars as pl

from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.extractors import csv_reader
from j6p.data_pipeline.loaders import return_only
from j6p.data_pipeline.validation import InvalidDataError, validate
from j6p.validation_categories import LikelyInternalTransfer, ReturnedPayment

# --- All steps: each skips transactions that an earlier one matched or marked ---


@dataclass(frozen=True)
class InternalTransferKey:
    exact: dict[str, pl.Expr]
    fuzzy: str
    fuzzy_tolerance: timedelta


def match_transactions(
    ledger: pl.LazyFrame,
    manual_corrections: pl.LazyFrame,
    *,
    is_return: pl.Expr,
    internal_transfer_key: InternalTransferKey,
) -> pl.LazyFrame:
    def match(ledger_and_corrections: pl.DataFrame) -> pl.DataFrame:
        is_correction = pl.col("Date").is_not_null()
        corrections = ledger_and_corrections.filter(is_correction)
        rows = ledger_and_corrections.filter(~is_correction).with_row_index("_row")
        corrected_rows = _apply_manual_corrections(rows, corrections)
        rows_with_returns = _match_returned_payments(corrected_rows)
        matched_rows = _match_internal_transfers(
            rows_with_returns, internal_transfer_key
        )
        return matched_rows.with_columns(
            pl.col("_pair").rank("dense").alias("Matched Pair ID")
        ).select(ledger_and_corrections.columns)

    # One step for all matching, so the ledger is read once: each extra reader makes
    # Polars plan the whole ledger again.
    ledger_and_corrections = pl.concat(
        [
            ledger.with_columns(
                is_return.alias("_is_return"),
                pl.lit(None, dtype=pl.UInt32).alias("Matched Pair ID"),
            ),
            manual_corrections,
        ],
        how="diagonal",
    )
    return ledger_and_corrections.map_batches(match).drop("Date", "Match", "_is_return")


# --- Manual corrections: match two transactions, or mark one ---


_TRANSACTION = ["Date", "Institution", "Account", "Amount"]
_DATE = pl.col("Posting Date").dt.date().alias("Date")


def build_manual_corrections_etl(path: Path) -> ETL:
    return ETL(
        extractors={"manual_corrections": csv_reader(path, comment_prefix="#")},
        transformer=_parse_manual_corrections,
        loader=return_only(),
    )


def _parse_manual_corrections(
    manual_corrections: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    is_incomplete = pl.any_horizontal(pl.col(_TRANSACTION).is_null())
    is_reimbursed = (pl.col("Transfer") == "Reimbursed").fill_null(False)
    has_match_or_mark = is_reimbursed | (
        pl.col("Match").is_null() != pl.col("Transfer").is_null()
    )
    is_known_mark = (
        pl.col("Transfer").is_in(["Internal", "External", "Reimbursed"]).fill_null(True)
    )
    has_mark_of_its_pair = pl.col("Match").is_null() | (
        pl.col("Transfer").n_unique().over("Match") == 1
    )
    is_in_a_pair = pl.col("Match").is_null() | (pl.len().over("Match") == 2)
    return AnnotatedLazyFrame(
        lazy_frame=manual_corrections.lazy_frame.filter(
            ~pl.all_horizontal(pl.all().is_null())
        )
        .with_columns(
            validate(
                pl.col("Date"),
                is_problem=is_incomplete
                | ~has_match_or_mark
                | ~is_known_mark
                | ~is_in_a_pair
                | ~has_mark_of_its_pair,
                message="[manual_corrections.csv] every line needs a date, "
                "institution, account and amount, and either a Match number that is "
                "on exactly two lines, or Internal or External as Transfer; "
                "Reimbursed can have a Match number too, on both lines",
                category=InvalidDataError,
                details=[*_TRANSACTION, "Match", "Transfer"],
            )
        )
        .with_columns(
            pl.col("Date").str.to_date("%Y-%m-%d"),
            pl.col("Amount").cast(pl.Decimal(18, 2)),
        ),
        annotations=manual_corrections.annotations,
    )


def _apply_manual_corrections(
    rows: pl.DataFrame, manual_corrections: pl.DataFrame
) -> pl.DataFrame:
    lines_with_rows = manual_corrections.select(
        *_TRANSACTION, "Match", pl.col("Transfer").alias("_mark")
    ).join(
        rows.select("_row", _DATE, "Posting Date", *_TRANSACTION[1:], "Transfer"),
        on=_TRANSACTION,
        how="left",
    )
    fits_one_transaction = (
        pl.col("_row").is_not_null()
        & (pl.len().over(_TRANSACTION) == 1)
        & (pl.len().over("_row") == 1)
    )
    is_transfer = pl.col("Institution", "Account").n_unique().over("Match") > 1
    # The ledger is sorted from newest to oldest, so on the same day the original is
    # the last row.
    mark_of_original = (
        pl.col("Transfer")
        .sort_by("Posting Date", "_row", descending=[False, True])
        .first()
        .over("Match")
    )
    corrections = lines_with_rows.select(
        validate(
            pl.col("_row"),
            is_problem=~fits_one_transaction,
            message="[manual_corrections.csv] these lines don't fit exactly one "
            "transaction in the ledger",
            category=InvalidDataError,
            details=_TRANSACTION,
        ),
        pl.when(pl.col("_mark").is_not_null())
        .then("_mark")
        .when(pl.any_horizontal(is_transfer))
        .then(pl.lit("Internal"))
        .otherwise(mark_of_original)
        .alias("_mark"),
        pl.when(pl.col("Match").is_not_null())
        .then(pl.col("_row").min().over("Match"))
        .alias("_pair"),
        pl.lit(True).alias("_is_corrected"),
    )
    return (
        rows.join(corrections, on="_row", how="left", maintain_order="left")
        .with_columns(
            pl.when("_is_corrected")
            .then("_mark")
            .otherwise("Transfer")
            .alias("Transfer"),
            pl.col("_is_corrected").fill_null(False),
        )
        .drop("_mark")
    )


# --- Returned payments: the opposite amount in the same account, shortly before ---


_LONGEST_TIME_UNTIL_RETURN = timedelta(days=5)


def _match_returned_payments(rows: pl.DataFrame) -> pl.DataFrame:
    account = ["Institution", "Account", "Currency"]
    uncorrected_rows = rows.filter(~pl.col("_is_corrected"))
    originals = uncorrected_rows.filter(~pl.col("_is_return")).select(
        pl.col("_row").alias("_original"),
        *account,
        -pl.col("Amount"),
        pl.col("Posting Date").alias("_original_date"),
        pl.col("Transfer").alias("_original_mark"),
    )
    time_until_return = pl.col("Posting Date") - pl.col("_original_date")
    is_shortly_before = time_until_return.is_between(
        timedelta(0), _LONGEST_TIME_UNTIL_RETURN
    )
    has_one_original = (pl.col("_originals") == 1) & (pl.len().over("_original") == 1)
    details = [_DATE, *_TRANSACTION[1:]]
    returns = (
        uncorrected_rows.filter("_is_return")
        .join(originals, on=[*account, "Amount"], how="left")
        .group_by("_row", "Posting Date", *account, "Amount")
        .agg(
            is_shortly_before.fill_null(False).sum().alias("_originals"),
            pl.col("_original", "_original_date", "_original_mark")
            .filter(is_shortly_before)
            .first(),
        )
        .select(
            "_row",
            pl.col("_original_mark"),
            validate(
                validate(
                    pl.col("_original"),
                    is_problem=~has_one_original,
                    message="no payment, or more than one, could be the one that was "
                    "returned; add these to manual_corrections.csv",
                    category=InvalidDataError,
                    details=[*details, pl.col("_originals").alias("Possible Payments")],
                ),
                is_problem=has_one_original,
                message="returned payments, matched automatically",
                category=ReturnedPayment,
                details=[
                    *details,
                    pl.col("_original_date").dt.date().alias("Returned Payment Of"),
                    pl.col("_original_mark").fill_null("External").alias("Marked"),
                ],
            ),
        )
    )
    pairs = returns.select(
        pl.concat_list("_row", "_original").alias("_row"),
        pl.col("_row").alias("_return"),
        "_original_mark",
    ).explode("_row")
    return (
        rows.join(pairs, on="_row", how="left", maintain_order="left")
        .with_columns(
            pl.when(pl.col("_return").is_not_null())
            .then("_original_mark")
            .otherwise("Transfer")
            .alias("Transfer"),
            pl.coalesce("_pair", "_return").alias("_pair"),
        )
        .drop("_return", "_original_mark")
    )


# --- Internal transfers: the amount sent arrives in another account ---


def _match_internal_transfers(
    rows: pl.DataFrame, key: InternalTransferKey
) -> pl.DataFrame:
    unmatched_rows = rows.filter(~pl.col("_is_corrected"), pl.col("_pair").is_null())
    pairs = _choose_pairs(_find_candidates(unmatched_rows, key), key)
    transfer_of_each_row = pairs.select(
        pl.concat_list("_row_out", "_row_in").alias("_row"),
        pl.col("_row_out").alias("_transfer"),
    ).explode("_row")
    return (
        rows.join(transfer_of_each_row, on="_row", how="left", maintain_order="left")
        .with_columns(
            pl.when(pl.col("_transfer").is_not_null())
            .then(pl.lit("Internal"))
            .otherwise("Transfer")
            .alias("Transfer"),
            pl.coalesce("_pair", "_transfer").alias("_pair"),
        )
        .drop("_transfer")
    )


def _find_candidates(rows: pl.DataFrame, key: InternalTransferKey) -> pl.DataFrame:
    columns = list(
        dict.fromkeys(
            ["_row", "Institution", "Account", "Amount", "Transfer"]
            + [*key.exact, key.fuzzy]
        )
    )
    amount = pl.element().struct.field("Amount")
    rows_with_same_key = (
        rows.filter(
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


def _choose_pairs(candidates: pl.DataFrame, key: InternalTransferKey) -> pl.DataFrame:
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
        pl.col("Account_out").alias("From Account"),
        pl.col(f"{key.fuzzy}_in").alias(f"{key.fuzzy} in"),
        pl.col("Institution_in").alias("To"),
        pl.col("Account_in").alias("To Account"),
        *[pl.col(f"{column}_out").alias(column) for column in key.exact],
    ]
    is_pair = validate(
        validate(
            has_internal_side & is_taken_by_out & is_taken_by_in,
            is_problem=is_unclear,
            message="several rows could be the counterparty of these transfers; "
            "match them in manual_corrections.csv",
            category=InvalidDataError,
            details=details,
        ),
        is_problem=~has_internal_side,
        message="likely internal transfers, neither side marked Internal",
        category=LikelyInternalTransfer,
        details=details,
    )
    # The checks are in the filter, so Polars runs them on every candidate.
    return candidates.filter(is_pair).select("_row_out", "_row_in")
