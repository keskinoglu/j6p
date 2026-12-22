"""Loaders: the final ETL stage — return the annotated frame, optionally persist it.

A loader is the `loader` of an `ETL` (see `j6p.data_pipeline.etl`).
Every loader returns the annotated frame so the pipeline continues.
The writers add a step to the plan that writes the table when the plan is
run and passes it on, so later steps continue from the written table and
nothing is computed twice; `return_only` adds nothing.

Each factory returns a closure named `loader` — uniform with
`j6p.data_pipeline.extractors` / `j6p.data_pipeline.transformers`.
"""

from collections.abc import Callable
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
    """Return a loader that writes the frame to a Parquet file."""
    p = Path(path)

    def write(data_frame: pl.DataFrame) -> None:
        data_frame.write_parquet(p)

    def loader(annotated_lazy_frame: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
        return _add_write_to_plan(annotated_lazy_frame, write)

    return loader


def csv_writer(path: str | Path) -> Loader:
    """Return a loader that writes the frame to a CSV file in local wall time."""
    p = Path(path)

    def write(data_frame: pl.DataFrame) -> None:
        _without_time_zones(data_frame).write_csv(p)

    def loader(annotated_lazy_frame: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
        return _add_write_to_plan(annotated_lazy_frame, write)

    return loader


def xlsx_writer(path: str | Path) -> Loader:
    """Return a loader that writes the frame to an xlsx file in local wall time."""
    p = Path(path)

    def write(data_frame: pl.DataFrame) -> None:
        _without_time_zones(data_frame).write_excel(
            p,
            autofit=True,
            freeze_panes="A2",
            dtype_formats={pl.Datetime: "yyyy-mm-dd hh:mm:ss"},
        )

    def loader(annotated_lazy_frame: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
        return _add_write_to_plan(annotated_lazy_frame, write)

    return loader


def _add_write_to_plan(
    annotated_lazy_frame: AnnotatedLazyFrame,
    write: Callable[[pl.DataFrame], None],
) -> AnnotatedLazyFrame:
    """Add a step that writes the whole table and passes it on unchanged.

    The step runs once per run, also when later steps read the table more than
    once. Its pushdowns are off, so later filters and column picks can't trim
    the table before it is written.
    """

    def write_and_pass_on(data_frame: pl.DataFrame) -> pl.DataFrame:
        write(data_frame)
        return data_frame

    return AnnotatedLazyFrame(
        lazy_frame=annotated_lazy_frame.lazy_frame.map_batches(write_and_pass_on),
        annotations=annotated_lazy_frame.annotations,
    )


def _without_time_zones(data_frame: pl.DataFrame) -> pl.DataFrame:
    return data_frame.with_columns(
        cs.datetime(time_zone="*").dt.replace_time_zone(None)
    )
