from datetime import timedelta

import polars as pl

from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Loader
from j6p.data_pipeline.loaders import return_only
from j6p.data_pipeline.transformers import stack
from j6p.data_pipeline.validation import MissingData, validate
from j6p.internal_transfer_matching import InternalTransferKey, match_transactions

_IS_OUT = pl.col("Amount") < 0
_INTERNAL_TRANSFER_KEY = InternalTransferKey(
    # What the sender says will arrive is compared with what arrived.
    exact={
        "Arriving Currency": pl.when(_IS_OUT)
        .then("Counterparty Currency")
        .otherwise("Currency"),
        "Arriving Amount": pl.when(_IS_OUT)
        .then("Counterparty Amount")
        .otherwise(pl.col("Amount") + pl.col("Fee").fill_null(0)),
    },
    fuzzy="Posting Date",
    fuzzy_tolerance=timedelta(days=5),
)
_IS_RETURN = (
    pl.col("Bank Type")
    .is_in(["Electronic Return Item", "Returned Insufficient Funds"])
    .fill_null(False)
)
_COUNTERPARTIES_SAYING_NOTHING = ["Electronic Deposit", "Electronic Withdrawal"]


def build_ledger_etl(
    *,
    normalized_schwab_checking: ETL | None,
    normalized_citi_checking: ETL | None,
    normalized_ing_de_checking: ETL | None,
    normalized_wise: ETL | None,
    manual_corrections: ETL,
    loader: Loader,
) -> ETL:
    normalized_banks = {
        "Schwab": normalized_schwab_checking,
        "Citi": normalized_citi_checking,
        "ING": normalized_ing_de_checking,
        "Wise": normalized_wise,
    }
    ledger_entries = ETL(
        extractors={
            name: _build_ledger_entries_etl(normalized_bank)
            for name, normalized_bank in normalized_banks.items()
            if normalized_bank is not None
        },
        transformer=stack(),
        loader=return_only(),
    )
    return ETL(
        extractors={
            "ledger_entries": ledger_entries,
            "manual_corrections": manual_corrections,
        },
        transformer=_match_transactions_and_mark_the_rest_external,
        loader=loader,
    )


def _build_ledger_entries_etl(normalized_transactions: ETL) -> ETL:
    return ETL(
        extractors={"transactions_of_one_bank": normalized_transactions},
        transformer=_convert_posting_dates_to_utc,
        loader=return_only(),
    )


def _convert_posting_dates_to_utc(
    transactions_of_one_bank: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    return AnnotatedLazyFrame(
        lazy_frame=transactions_of_one_bank.lazy_frame.with_columns(
            pl.col("Posting Date").dt.convert_time_zone("UTC")
        ),
        annotations=transactions_of_one_bank.annotations,
    )


def _match_transactions_and_mark_the_rest_external(
    ledger_entries: AnnotatedLazyFrame, manual_corrections: AnnotatedLazyFrame
) -> AnnotatedLazyFrame:
    return AnnotatedLazyFrame(
        lazy_frame=match_transactions(
            ledger_entries.lazy_frame,
            manual_corrections.lazy_frame,
            is_return=_IS_RETURN,
            internal_transfer_key=_INTERNAL_TRANSFER_KEY,
        )
        .drop("Bank Type")
        .with_columns(
            validate(
                pl.col("Transfer").fill_null("External"),
                is_problem=pl.col("Transfer").is_null()
                & pl.col("Counterparty").is_in(_COUNTERPARTIES_SAYING_NOTHING),
                message="marked External, but the counterparty is unknown "
                "without the statement",
                category=MissingData,
                details=[
                    pl.col("Posting Date").dt.date().alias("Day"),
                    "Institution",
                    "Counterparty",
                ],
            )
        )
        .sort("Posting Date", descending=True, maintain_order=True),
        annotations={
            "children": {
                "ledger_entries": ledger_entries.annotations,
                "manual_corrections": manual_corrections.annotations,
            }
        },
    )
