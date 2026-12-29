from ledger import OUTPUT_DIR, ledger

from j6p.analysis.reimbursements import build_reimbursement_candidates_etl
from j6p.data_pipeline.loaders import xlsx_writer

CANDIDATES_FILE = OUTPUT_DIR / "reimbursement_candidates.xlsx"

# Lines of correct pairs can be added to manual_corrections.csv.
reimbursement_candidates = build_reimbursement_candidates_etl(
    ledger,
    within="31d",  # or "2w", "1mo"
    # Optional: limit each side with conditions on any ledger column. This needs
    # `import polars as pl` above.
    # paid_out=pl.col("Account") == "My Checking Account",
    # paid_back=pl.col("Counterparty").str.contains("My Employer"),
    # paid_back=(pl.col("Account") == "My Other Account")
    # & pl.col("Counterparty").is_in(["Person A", "Person B"]),
    loader=xlsx_writer(CANDIDATES_FILE),
)

if __name__ == "__main__":
    candidates = reimbursement_candidates.run().data_frame
    print(f"{candidates.height // 2} possible pairs written to {CANDIDATES_FILE}")
