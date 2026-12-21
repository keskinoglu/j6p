from collections.abc import Sequence

import polars as pl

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
