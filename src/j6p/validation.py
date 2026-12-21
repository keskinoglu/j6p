import warnings
from collections.abc import Sequence
from pathlib import Path

import polars as pl

# --- Categories ---


# Not a Warning, so no setting can turn it into one: it always stops.
class InvalidDataError(Exception):
    pass


class UnusedFiles(Warning):
    pass


class UnknownType(Warning):
    pass


class SourcesDisagree(Warning):
    pass


class MissingBalance(Warning):
    pass


# --- Values: check a value where it is used ---


def validate(
    value: pl.Expr, *, is_problem: pl.Expr, message: str, category: type[Exception]
) -> pl.Expr:
    def report(problems: pl.Series) -> pl.Series:
        if problems.any():
            if not issubclass(category, Warning):
                raise category(message)
            warnings.warn(message, category)
        return pl.repeat(True, len(problems), eager=True)

    # Always true, so the value stays the same, but Polars has to run the report.
    return pl.when(is_problem.map_batches(report, return_dtype=pl.Boolean)).then(value)


# --- Files: is everything in the folder read? ---


def warn_about_unused_files(folder: Path, *, used_paths: Sequence[Path]) -> None:
    all_paths = {path for path in folder.rglob("*") if path.is_file()}
    unused_paths = all_paths - set(used_paths)
    if unused_paths:
        warnings.warn(
            f"{len(unused_paths)} files in {folder} are not read", UnusedFiles
        )


# --- Schema: does the export still look the way we built for? ---


def stop_if_columns_changed(
    export: pl.LazyFrame,
    *,
    expected_columns: Sequence[str],
    optional_columns: Sequence[str] = (),
) -> pl.LazyFrame:
    # Only the names are checked here; the strict conversions check the values.
    present_types = export.collect_schema()
    return export.match_to_schema(
        {
            name: present_types.get(name, pl.String)
            for name in [*expected_columns, *optional_columns]
        },
        missing_columns={
            **dict.fromkeys(expected_columns, "raise"),
            **dict.fromkeys(optional_columns, "insert"),
        },
        extra_columns="raise",
    )
