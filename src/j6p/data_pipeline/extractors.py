"""Extractors: generic readers that produce a single AnnotatedLazyFrame.

An `Extractor` is one of the `extractors` of an `ETL` (see `j6p.data_pipeline.etl`).
These readers know file formats only, never sources. Text formats (CSV, TXT,
Excel) are read as strings so the data stays exactly as written; typed formats
(JSON, NDJSON, Parquet) keep the types they store. Every reader passes extra
keyword arguments through to Polars, and scans lazily where Polars can.
"""

from pathlib import Path

import polars as pl

from .datatypes import AnnotatedLazyFrame, Extractor


def csv_reader(
    path: str | Path, *, infer_schema: bool = False, **scan_csv_options
) -> Extractor:
    """Return a lazy reader for a CSV file, every column a string by default."""
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        lazy_frame = pl.scan_csv(p, infer_schema=infer_schema, **scan_csv_options)

        annotations = {"source_path": p}
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor


def json_reader(path: str | Path, **read_json_options) -> Extractor:
    """Return a reader for a JSON file holding an array of records.

    Polars cannot scan regular JSON lazily, so the file is read eagerly and
    then made lazy; use `ndjson_reader` for newline-delimited JSON.
    """
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        lazy_frame = pl.read_json(p, **read_json_options).lazy()

        annotations = {"source_path": p}
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor


def ndjson_reader(path: str | Path, **scan_ndjson_options) -> Extractor:
    """Return a lazy reader for a newline-delimited JSON file."""
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        lazy_frame = pl.scan_ndjson(p, **scan_ndjson_options)

        annotations = {"source_path": p}
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor


def parquet_reader(path: str | Path, **scan_parquet_options) -> Extractor:
    """Return a lazy reader for a Parquet file."""
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        lazy_frame = pl.scan_parquet(p, **scan_parquet_options)

        annotations = {"source_path": p}
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor


def txt_reader(path: str | Path, **scan_lines_options) -> Extractor:
    """Return a lazy reader for a text file, one row per line in a `line` column."""
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        lazy_frame = pl.scan_lines(p, **scan_lines_options)

        annotations = {"source_path": p}
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor


def xls_reader(
    path: str | Path, *, infer_schema_length: int | None = 0, **read_excel_options
) -> Extractor:
    """Return a reader for an Excel file (.xls / .xlsx), every column a string by
    default.

    Polars cannot scan Excel lazily, so the file is read eagerly and then made
    lazy. Requires an Excel engine (fastexcel for the default calamine engine).
    """
    p = Path(path)

    def extractor() -> AnnotatedLazyFrame:
        lazy_frame = pl.read_excel(
            p, infer_schema_length=infer_schema_length, **read_excel_options
        ).lazy()

        annotations = {"source_path": p}
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return extractor
