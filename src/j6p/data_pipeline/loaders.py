"""Loaders: the final ETL stage — return the annotated frame, optionally persist it.

A loader is the `loader` of a `LeafETL`/`NodeETL` (see `j6p.data_pipeline.etl`).
Every loader returns the annotated frame so the pipeline continues;
`parquet_writer` also persists the inner lazy frame as a side effect,
`return_only` does not.

Each factory returns a closure named `loader` — uniform with
`j6p.data_pipeline.extractors` / `j6p.data_pipeline.transformers`.
"""

from pathlib import Path

import polars as pl
import polars.selectors as cs

from .datatypes import AnnotatedLazyFrame, Loader


def return_only() -> Loader:
    """Return the no-op loader: persist nowhere; only return the annotated frame."""

    def loader(annotated_lazy_frame: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
        return annotated_lazy_frame

    return loader


def parquet_writer(path: str | Path) -> Loader:
    """Return a loader that writes the frame to a Parquet file, then returns
    the annotated frame.
    """
    p = Path(path)

    def loader(annotated_lazy_frame: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
        annotated_lazy_frame.lazy_frame.collect().write_parquet(p)
        return annotated_lazy_frame

    return loader


def csv_writer(path: str | Path) -> Loader:
    """Return a loader that writes the frame to a CSV file in local wall time."""
    p = Path(path)

    def loader(annotated_lazy_frame: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
        timezone_aware_datetimes = cs.datetime(time_zone="*")
        lazy_frame_without_time_zones = annotated_lazy_frame.lazy_frame.with_columns(
            timezone_aware_datetimes.dt.replace_time_zone(None)
        )
        lazy_frame_without_time_zones.collect().write_csv(p)
        return annotated_lazy_frame

    return loader


def xlsx_writer(path: str | Path) -> Loader:
    """Return a loader that writes the frame to an xlsx file in local wall time."""
    p = Path(path)

    def loader(annotated_lazy_frame: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
        timezone_aware_datetimes = cs.datetime(time_zone="*")
        lazy_frame_without_time_zones = annotated_lazy_frame.lazy_frame.with_columns(
            timezone_aware_datetimes.dt.replace_time_zone(None)
        )
        lazy_frame_without_time_zones.collect().write_excel(
            p,
            autofit=True,
            freeze_panes="A2",
            dtype_formats={pl.Datetime: "yyyy-mm-dd hh:mm:ss"},
        )
        return annotated_lazy_frame

    return loader
