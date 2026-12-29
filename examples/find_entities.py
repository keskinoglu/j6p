from ledger import OUTPUT_DIR, ledger

from j6p.analysis.entity_matching import build_entity_candidates_etl
from j6p.data_pipeline.loaders import xlsx_writer

CANDIDATES_FILE = OUTPUT_DIR / "entity_candidates.xlsx"

# Add the names to entities.toml: to the entity they look like, or as a new one.
entity_candidates = build_entity_candidates_etl(
    ledger,
    at_least=0.35,  # from 0 to 1, where 1 is the same name
    # Optional: limit the names with a condition on any ledger column. This needs
    # `import polars as pl` above.
    # only=pl.col("Posting Date").dt.year() >= 2025,
    loader=xlsx_writer(CANDIDATES_FILE),
)

if __name__ == "__main__":
    candidates = entity_candidates.run().data_frame
    print(f"{candidates.height} names without an entity written to {CANDIDATES_FILE}")
