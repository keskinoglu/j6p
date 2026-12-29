import tomllib
from pathlib import Path

import polars as pl

from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Extractor
from j6p.data_pipeline.loaders import return_only
from j6p.data_pipeline.validation import InvalidDataError, validate
from j6p.validation_categories import SeveralEntities

# --- entities.toml: one row per text ---


_SCHEMA = {
    "Entity": pl.String,
    "Match": pl.String,  # exact or contains
    "Text": pl.List(pl.String),
    "Internal Out": pl.Boolean,
    "Internal In": pl.Boolean,
    "Wrong Settings": pl.String,
}


def build_entities_etl(path: Path) -> ETL:
    return ETL(
        extractors={"entities": _build_entities_reader(path)},
        transformer=_parse_entities,
        loader=return_only(),
    )


def _build_entities_reader(path: Path) -> Extractor:
    def extractor() -> AnnotatedLazyFrame:
        # Stops when an entity is in the file twice.
        entities = tomllib.loads(path.read_text(encoding="utf-8"))
        rows = [
            {
                "Entity": name,
                "Match": match,
                "Text": settings.get(match) or None,
                "Internal Out": settings.get("internal") in (True, "OUT"),
                "Internal In": settings.get("internal") in (True, "IN"),
                "Wrong Settings": ", ".join(
                    setting
                    for setting, value in settings.items()
                    if not _is_valid(setting, value)
                ),
            }
            for name, settings in entities.items()
            for match in ("exact", "contains")
        ]
        return AnnotatedLazyFrame(
            lazy_frame=pl.LazyFrame(rows, schema=_SCHEMA),
            annotations={"source_path": path},
        )

    return extractor


def _is_valid(setting: str, value: object) -> bool:
    if setting == "internal":
        return value in (True, False, "OUT", "IN")
    return setting in ("exact", "contains") and isinstance(value, list)


def _parse_entities(entities: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
    entity, text = pl.col("Entity"), pl.col("Text")
    has_no_texts = text.is_null().all().over("Entity")
    is_text_of_several = text.is_not_null() & (
        entity.n_unique().over("Match", text.str.to_lowercase()) > 1
    )
    is_written_in_two_ways = entity.n_unique().over(entity.str.to_lowercase()) > 1
    checked_entity = validate(
        validate(
            entity,
            # An empty text would be in every counterparty.
            is_problem=has_no_texts | (text == "") | (pl.col("Wrong Settings") != ""),
            message="[entities.toml] every entity needs a list of texts as exact or "
            'contains, and can only have internal = true, "OUT" or "IN" besides',
            category=InvalidDataError,
            details=["Entity", "Text", "Wrong Settings"],
        ),
        is_problem=is_text_of_several | is_written_in_two_ways,
        message="[entities.toml] the same entity or text is in the file twice",
        category=InvalidDataError,
        details=["Entity", "Match", "Text"],
    )
    return AnnotatedLazyFrame(
        lazy_frame=entities.lazy_frame.explode("Text")
        .with_columns(text.str.strip_chars())
        .with_columns(checked_entity.alias("Entity"))
        .drop("Wrong Settings"),
        annotations=entities.annotations,
    )


# --- Transactions: the entity that fits the counterparty ---


def add_entities(transactions: pl.LazyFrame, entities: pl.LazyFrame) -> pl.LazyFrame:
    counterparty = pl.col("Counterparty").str.strip_chars().str.to_lowercase()
    text = pl.col("Text").str.to_lowercase()
    is_exact = pl.col("Match") == "exact"
    fits = (
        pl.when(is_exact)
        .then(counterparty == text)
        .otherwise(counterparty.str.contains(text, literal=True))
    )
    entity_of_counterparty = (
        transactions.select(pl.col("Counterparty").unique())
        .join(entities, how="cross")
        .filter(fits)
        .filter(is_exact | ~is_exact.any().over("Counterparty"))
        .group_by("Counterparty")
        .agg(
            pl.col("Entity").unique().sort().alias("Entities"),
            # With several entities, only what they agree on.
            pl.col("Internal Out", "Internal In").all(),
        )
        .with_columns(_take_the_only_entity().alias("Entity"))
        .drop("Entities")
    )
    is_internal = (
        pl.when(pl.col("Amount") < 0)
        .then("Internal Out")
        .when(pl.col("Amount") > 0)
        .then("Internal In")
        .fill_null(False)
    )
    return (
        transactions.join(
            entity_of_counterparty,
            on="Counterparty",
            how="left",
            maintain_order="left",
        )
        .with_columns(is_internal.alias("_is_internal"))
        .drop("Internal Out", "Internal In")
    )


def _take_the_only_entity() -> pl.Expr:
    entities = pl.col("Entities")
    has_several = entities.list.len() > 1
    return validate(
        pl.when(~has_several).then(entities.list.first()),
        is_problem=has_several,
        message="several entities fit these counterparties, so none was chosen; "
        "change entities.toml so that only one fits",
        category=SeveralEntities,
        details=["Counterparty", entities.list.join(" | ").alias("Entities")],
    )
