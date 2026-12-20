import polars as pl

from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Loader
from j6p.data_pipeline.loaders import return_only
from j6p.data_pipeline.transformers import stack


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
        transformer=_mark_remaining_transfers_as_external,
        loader=loader,
    )


def _build_ledger_entries_etl(normalized_transactions: ETL) -> ETL:
    return ETL(
        extractors={"transactions": normalized_transactions},
        transformer=_convert_posting_dates_to_utc,
        loader=return_only(),
    )


def _convert_posting_dates_to_utc(
    transactions: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    return AnnotatedLazyFrame(
        lazy_frame=transactions.lazy_frame.with_columns(
            pl.col("Posting Date").dt.convert_time_zone("UTC")
        ),
        annotations=transactions.annotations,
    )


def _mark_remaining_transfers_as_external(
    ledger_entries: AnnotatedLazyFrame,
) -> AnnotatedLazyFrame:
    return AnnotatedLazyFrame(
        lazy_frame=ledger_entries.lazy_frame.with_columns(
            pl.col("Transfer").fill_null("External")
        ).sort("Posting Date", descending=True, maintain_order=True),
        annotations=ledger_entries.annotations,
    )
