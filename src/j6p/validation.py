import warnings
from collections.abc import Sequence
from pathlib import Path

import polars as pl

# --- Categories ---


class InvalidDataError(Exception):
    # Data that can't be right. Not a Warning, so it always stops.
    pass


class UnusedFiles(Warning):
    # A file is present but unread.
    pass


class UnknownType(Warning):
    # A transaction type that isn't in the list of known types.
    pass


class SourcesDisagree(Warning):
    # Two exports say different things about the same transactions.
    pass


class MissingData(Warning):
    # Information needed for an accurate result is missing.
    pass


class BalanceGap(Warning):
    # Balances don't add up, so an adjustment row fills the gap.
    pass


class LikelyInternalTransfer(Warning):
    # Two rows that look like one move between own accounts, neither marked Internal.
    pass


class ReturnedPayment(Warning):
    # A returned payment, matched automatically with the payment it returns.
    pass


# --- Values: check a value where it is used ---


def validate(
    value: pl.Expr,
    *,
    is_problem: pl.Expr,
    message: str,
    category: type[Exception],
    details: list[str | pl.Expr],
) -> pl.Expr:
    def report(rows: pl.Series) -> pl.Series:
        problems = (
            rows.struct.unnest()
            .filter("_is_problem")
            .drop("_is_problem")
            .unique(maintain_order=True)
        )
        if problems.height:
            message_with_problems = f"{message}:\n{_format_table(problems)}"
            if not issubclass(category, Warning):
                raise category(message_with_problems)
            warnings.warn(message_with_problems, category)
        return pl.repeat(True, len(rows), eager=True)

    # Always true, so the value stays the same, but Polars has to run the report.
    rows = pl.struct(is_problem.alias("_is_problem"), *details)
    return pl.when(rows.map_batches(report, return_dtype=pl.Boolean)).then(value)


def _format_table(problems: pl.DataFrame) -> str:
    with pl.Config(
        tbl_rows=4,
        tbl_hide_dataframe_shape=True,
        tbl_hide_column_data_types=True,
        fmt_str_lengths=200,
        tbl_width_chars=200,
    ):
        return str(problems)


# --- Files: is everything in the folder read? ---


def warn_about_unused_files(folder: Path, *, used_paths: Sequence[Path]) -> None:
    all_paths = {path for path in folder.rglob("*") if path.is_file()}
    unused_paths = all_paths - set(used_paths)
    if unused_paths:
        unused_names = sorted(str(path.relative_to(folder)) for path in unused_paths)
        warnings.warn(
            f"{len(unused_paths)} files not read in {folder}:\n  "
            + "\n  ".join(unused_names),
            UnusedFiles,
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
