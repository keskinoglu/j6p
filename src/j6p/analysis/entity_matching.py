import polars as pl

from j6p.data_pipeline import ETL, AnnotatedLazyFrame
from j6p.data_pipeline.datatypes import Loader, Transformer

_ANY = pl.lit(True)
_MOST_TEXTS_SHOWN = 10
_LETTERS_COMPARED = 3
# Words that banks add to a name. With them, a gas and a phone company look alike.
_BANK_WORDS = (
    r"\b(ach|electronic|debit|credit|deposit|withdrawal|visa|card|purchase"
    r"|point of sale|instant payment|bill payment|mobile banking|p2p|zelle"
    r"|funds transfer|internet transfer|checking account)\b"
)


def build_entity_candidates_etl(
    ledger: ETL,
    *,
    at_least: float,
    only: pl.Expr = _ANY,
    loader: Loader,
) -> ETL:
    return ETL(
        extractors={"ledger": ledger},
        transformer=_build_entity_finder(at_least, only),
        loader=loader,
    )


def _build_entity_finder(at_least: float, only: pl.Expr) -> Transformer:
    def transformer(ledger: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
        names = _group_by_name(
            ledger.lazy_frame.filter(
                pl.col("Counterparty").is_not_null(),
                pl.col("Entity").is_not_null() | only,
            )
        ).cache()
        return AnnotatedLazyFrame(
            lazy_frame=_add_similar_names(
                names.filter(pl.col("Entity").is_null()),
                _find_similar_names(names, at_least),
            ),
            annotations=ledger.annotations,
        )

    return transformer


# --- Names: one row for all texts that only differ in numbers and bank words ---


def _group_by_name(transactions: pl.LazyFrame) -> pl.LazyFrame:
    counterparty = pl.col("Counterparty")
    texts = counterparty.unique().sort()
    quoted_text = pl.format(
        '"{}"',
        pl.element()
        .str.replace_all("\\", "\\\\", literal=True)
        .str.replace_all('"', '\\"', literal=True),
    )
    return (
        transactions.group_by(_clean(counterparty).alias("_name"), "Entity")
        .agg(
            counterparty.mode().sort().first(),
            pl.len().alias("Transactions"),
            pl.col("Posting Date").dt.date().min().alias("First"),
            pl.col("Posting Date").dt.date().max().alias("Last"),
            texts.len().alias("Different Texts"),
            texts.head(_MOST_TEXTS_SHOWN).alias("Texts for entities.toml"),
        )
        .with_columns(
            pl.col("Texts for entities.toml").list.eval(quoted_text).list.join(", ")
        )
        .sort("_name", "Entity")
        .with_row_index("_id")
    )


def _clean(counterparty: pl.Expr) -> pl.Expr:
    text = (
        counterparty.str.normalize("NFKD")
        .str.replace_all(r"\p{M}", "")
        .str.to_lowercase()
    )
    without_numbers = text.str.replace_all(r"\S*\d\S*", " ")
    words = (
        without_numbers.str.replace_all(r"[^\p{L}]+", " ")
        .str.replace_all(_BANK_WORDS, " ")
        .str.extract_all(r"\S+")
        # Schwab's text can hold the same name twice.
        .list.unique(maintain_order=True)
    )
    return pl.when(words.list.len() > 0).then(words.list.join(" ")).otherwise(text)


# --- Similar names: they share many pieces of three letters, above all rare ones ---


def _find_similar_names(names: pl.LazyFrame, at_least: float) -> pl.LazyFrame:
    pieces = _split_into_weighted_pieces(names).cache()
    similar_name = pl.coalesce("Entity", "Counterparty")
    return (
        pieces.filter(pl.col("Entity").is_null())
        .select("_id", "_piece", "_weight")
        .join(pieces, on="_piece", suffix="_other")
        .filter(pl.col("_id") != pl.col("_id_other"))
        .group_by("_id", "_id_other")
        .agg(
            (pl.col("_weight") * pl.col("_weight_other")).sum().alias("Score"),
            similar_name.first().alias("Looks Like"),
            pl.col("Entity").is_not_null().first().alias("Is an Entity"),
        )
        .filter(pl.col("Score") >= at_least)
        # An entity can have many names; the closest one counts.
        .group_by("_id", "Looks Like", "Is an Entity")
        .agg(pl.col("Score").max())
        .sort("Score", "Looks Like", descending=[True, False])
        .group_by("_id", maintain_order=True)
        .agg(
            pl.col("Looks Like", "Is an Entity", "Score").first(),
            pl.col("Looks Like").slice(1, 3).str.join(" | ").alias("Also Looks Like"),
        )
    )


def _split_into_weighted_pieces(names: pl.LazyFrame) -> pl.LazyFrame:
    name = pl.format(" {} ", "_name")
    start = pl.int_ranges(0, name.str.len_chars() - _LETTERS_COMPARED + 1)
    names_with_piece = pl.len().over("_piece")
    rarity = ((1 + pl.col("_names")) / (1 + names_with_piece)).log()
    weight = pl.col("_times") * rarity
    return (
        names.select(
            "_id",
            "Entity",
            "Counterparty",
            name.alias("_name"),
            start.alias("_start"),
            pl.len().alias("_names"),
        )
        .explode("_start")
        .with_columns(
            pl.col("_name").str.slice("_start", _LETTERS_COMPARED).alias("_piece")
        )
        .group_by("_id", "_piece")
        .agg(
            pl.col("Entity", "Counterparty", "_names").first(),
            pl.len().alias("_times"),
        )
        .with_columns(weight.alias("_weight"))
        # So that a name compared with itself scores 1.
        .with_columns(
            pl.col("_weight") / pl.col("_weight").pow(2).sum().sqrt().over("_id")
        )
    )


def _add_similar_names(
    names: pl.LazyFrame, similar_names: pl.LazyFrame
) -> pl.LazyFrame:
    return (
        names.join(similar_names, on="_id", how="left")
        .sort(
            "Score",
            "Transactions",
            "Counterparty",
            descending=[True, True, False],
            nulls_last=True,
        )
        .select(
            "Counterparty",
            "Transactions",
            "Looks Like",
            "Is an Entity",
            pl.col("Score").round(2),
            "Also Looks Like",
            "First",
            "Last",
            "Different Texts",
            "Texts for entities.toml",
        )
    )
