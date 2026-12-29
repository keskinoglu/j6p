import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from j6p.bank_normalization import build_known_balances_etl
from j6p.data_pipeline.extractors import txt_reader
from j6p.data_pipeline.loaders import return_only, xlsx_writer
from j6p.institutions.citi import (
    build_citi_checking_etl,
    build_normalized_citi_checking_etl,
)
from j6p.institutions.ing_de import (
    build_ing_de_checking_etl,
    build_normalized_ing_de_checking_etl,
)
from j6p.institutions.schwab import (
    build_normalized_schwab_checking_etl,
    build_schwab_checking_etl,
)
from j6p.institutions.wise import (
    build_normalized_wise_etl,
    build_wise_statement_periods_etl,
    build_wise_statements_etl,
    build_wise_transaction_history_etl,
)
from j6p.internal_transfer_matching import build_manual_corrections_etl
from j6p.ledger import build_ledger_etl
from j6p.settings import Settings

load_dotenv()

INPUT_DIR = Path(os.environ["INPUT_DIR"])
OUTPUT_DIR = Path(os.environ["OUTPUT_DIR"])

Settings(
    polars_engine="in-memory",
    unused_files="ignore",
    unknown_types="error",
    sources_disagree="warn",
    missing_data="warn",
).apply()

known_balances = build_known_balances_etl(INPUT_DIR / "known_balances.csv")
internal_counterparties = txt_reader(INPUT_DIR / "internal_counterparties.txt")

schwab_checking = build_normalized_schwab_checking_etl(
    build_schwab_checking_etl(INPUT_DIR / "schwab/banking", loader=return_only()),
    known_balances=known_balances,
    internal_counterparties=internal_counterparties,
    loader=return_only(),  # or xlsx_writer(OUTPUT_DIR / "schwab_normalized.xlsx")
)
citi_checking = build_normalized_citi_checking_etl(
    build_citi_checking_etl(INPUT_DIR / "citibank", loader=return_only()),
    known_balances=known_balances,
    internal_counterparties=internal_counterparties,
    loader=return_only(),  # or xlsx_writer(OUTPUT_DIR / "citi_normalized.xlsx")
)
ing_de_checking = build_normalized_ing_de_checking_etl(
    build_ing_de_checking_etl(INPUT_DIR / "ing-de", loader=return_only()),
    known_balances=known_balances,
    internal_counterparties=internal_counterparties,
    loader=return_only(),  # or xlsx_writer(OUTPUT_DIR / "ing_de_normalized.xlsx")
)
wise = build_normalized_wise_etl(
    statements=build_wise_statements_etl(INPUT_DIR / "wise", loader=return_only()),
    statement_periods=build_wise_statement_periods_etl(
        INPUT_DIR / "wise", loader=return_only()
    ),
    transaction_history=build_wise_transaction_history_etl(
        INPUT_DIR / "wise", loader=return_only()
    ),
    known_balances=known_balances,
    internal_counterparties=internal_counterparties,
    loader=return_only(),  # or xlsx_writer(OUTPUT_DIR / "wise_normalized.xlsx")
)

# Replace the ETL instance with None if no docs from that institution are in INPUT_DIR.
# If you set a bank to None, also delete its block above.
ledger = build_ledger_etl(
    normalized_schwab_checking=schwab_checking,
    normalized_citi_checking=citi_checking,
    normalized_ing_de_checking=ing_de_checking,
    normalized_wise=wise,
    manual_corrections=build_manual_corrections_etl(
        INPUT_DIR / "manual_corrections.csv"
    ),
    loader=xlsx_writer(OUTPUT_DIR / "ledger.xlsx"),
)

if __name__ == "__main__":
    print("Starting...")
    start = time.perf_counter()
    ledger.run()
    print(f"Done — {time.perf_counter() - start:.2f}s")
