from datetime import timedelta

import polars as pl

from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Loader
from j6p.data_pipeline.loaders import return_only
from j6p.data_pipeline.transformers import stack
from j6p.internal_transfer_matching import InternalTransferKey, match_internal_transfers

_INTERNAL_TRANSFER_KEY = InternalTransferKey(
    exact=["Counterparty Currency", "Counterparty Amount"],
    fuzzy="Posting Date",
    fuzzy_tolerance=timedelta(days=5),
)


def build_ledger_etl(
    *,
    normalized_schwab_checking: ETL,
    normalized_citi_checking: ETL,
    normalized_ing_de_checking: ETL,
    normalized_wise: ETL,
    loader: Loader,
) -> ETL:
    ledger_entries = ETL(
        extractors={
            "Schwab": _build_ledger_entries_etl(normalized_schwab_checking),
            "Citi": _build_ledger_entries_etl(normalized_citi_checking),
            "ING": _build_ledger_entries_etl(normalized_ing_de_checking),
            "Wise": _build_ledger_entries_etl(normalized_wise),
        },
        transformer=stack(),
        loader=return_only(),
    )
    return ETL(
        extractors={
            "ledger_entries": ledger_entries,
        },
        transformer=_match_internal_transfers_and_mark_the_rest_external,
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


def _match_internal_transfers_and_mark_the_rest_external(
    ledger_entries: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    return AnnotatedLazyFrame(
        lazy_frame=match_internal_transfers(
            ledger_entries.lazy_frame, _INTERNAL_TRANSFER_KEY
        )
        .with_columns(pl.col("Transfer").fill_null("External"))
        .sort("Posting Date", descending=True, maintain_order=True),
        annotations=ledger_entries.annotations,
    )
