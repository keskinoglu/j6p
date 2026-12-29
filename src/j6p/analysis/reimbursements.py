import polars as pl

from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Loader, Transformer

_DATE = pl.col("Posting Date").dt.date()
_SHOWN = [
    "Institution",
    "Account",
    "Amount",
    "Currency",
    "Counterparty",
    "Description",
]
_ANY = pl.lit(True)


def build_reimbursement_candidates_etl(
    ledger: ETL,
    *,
    within: str,
    paid_out: pl.Expr = _ANY,
    paid_back: pl.Expr = _ANY,
    loader: Loader,
) -> ETL:
    return ETL(
        extractors={"ledger": ledger},
        transformer=_build_reimbursement_finder(within, paid_out, paid_back),
        loader=loader,
    )


def _build_reimbursement_finder(
    within: str, paid_out: pl.Expr, paid_back: pl.Expr
) -> Transformer:
    def transformer(ledger: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
        unmatched = (
            ledger.lazy_frame.filter(
                pl.col("Transfer") == "External", pl.col("Matched Pair ID").is_null()
            )
            .with_row_index("_row")
            .cache()
        )
        pairs = _find_pairs(
            payments=unmatched.filter(pl.col("Amount") < 0, paid_out),
            returns=unmatched.filter(pl.col("Amount") > 0, paid_back),
            within=within,
        )
        return AnnotatedLazyFrame(
            lazy_frame=_put_each_transaction_on_a_row(pairs),
            annotations=ledger.annotations,
        )

    return transformer


# TODO: optionally match several payments that add up to one reimbursement.
def _find_pairs(
    *, payments: pl.LazyFrame, returns: pl.LazyFrame, within: str
) -> pl.LazyFrame:
    transaction = pl.struct(_DATE.alias("Date"), *_SHOWN)
    paid_on, returned_on = pl.col("_paid_on"), pl.col("_returned_on")
    return (
        payments.select(
            "Currency",
            pl.col("Amount").abs().alias("_amount"),
            pl.col("_row").alias("_payment"),
            _DATE.alias("_paid_on"),
            transaction.alias("_out"),
        )
        .join(
            returns.select(
                "Currency",
                pl.col("Amount").alias("_amount"),
                pl.col("_row").alias("_return"),
                _DATE.alias("_returned_on"),
                transaction.alias("_in"),
            ),
            on=["Currency", "_amount"],
        )
        .filter(returned_on.is_between(paid_on, paid_on.dt.offset_by(within)))
        .select(
            "_payment",
            "_return",
            "_out",
            "_in",
            # Made of the pair itself, so it stays the same in every search.
            pl.format("{}/{}/{}", paid_on, returned_on, "_amount").alias("Match"),
            (returned_on - paid_on).dt.total_days().alias("Days"),
            pl.max_horizontal(
                pl.len().over("_payment"), pl.len().over("_return")
            ).alias("Possible Matches"),
        )
    )


def _put_each_transaction_on_a_row(pairs: pl.LazyFrame) -> pl.LazyFrame:
    manual_correction = pl.concat_str(
        "Date",
        "Institution",
        "Account",
        "Amount",
        "Match",
        pl.lit("Reimbursed"),
        separator=",",
    )
    return (
        pairs.sort(
            "Possible Matches",
            pl.col("_out").struct.field("Date"),
            "_payment",
            "_return",
            descending=[False, True, False, False],
        )
        .select(
            "Match",
            "Days",
            "Possible Matches",
            pl.concat_list("_out", "_in").alias("_transaction"),
        )
        .explode("_transaction")
        .unnest("_transaction")
        .with_columns(manual_correction.alias("Line for manual_corrections.csv"))
    )
