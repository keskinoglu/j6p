## v0.6.0 (2026-12-29)

### BREAKING CHANGE

- Replace internal_counterparties.txt with entities.toml

### Feat

- **entity_matching.py**: suggest entities for names without one
- **entities.py,-bank_normalization.py,-banks**: name entities in one file
- **reimbursements.py,-internal_transfer_matching.py**: find and mark reimbursements

### Perf

- **pdf_statements.py**: read the page rotation once per page

## v0.5.0 (2026-12-29)

### Feat

- **ledger.py**: allow leaving out banks

## v0.4.1 (2026-12-26)

### Fix

- **wise.py**: stop warning about cancelled payments

## v0.4.0 (2026-12-26)

### Feat

- **ing_de.py,-pdf_statements.py**: read ing_de statements

## v0.3.1 (2026-12-26)

### Fix

- **citi.py,-schwab.py,-pdf_statements.py,-common_transformations.py,-ledger.py**: read older citi statements and stop false balance gaps

## v0.3.0 (2026-12-24)

### BREAKING CHANGE

- Core files moved.

### Feat

- **internal_transfer_matching.py**: show both accounts in warnings and errors about unmatched transfers
- **internal_transfer_matching.py,-ledger.py,-settings.py,-validation.py**: match returend payments and allow manual corrections
- **schwab.py,-citi.py,-normalized_bank.py**: read the type of schwab transactiosn from statement descriptions
- **citi.py,-normalized_bank.py**: give citi transactions a type from their description
- **pdf_statements.py,-citi.py,-schwab.py**: read citi pdf statements with a reader shared with schwab
- **normalized_bank.py,-banks,-ledger.py**: translate every bank's transaction types to one shared list
- **normalized_bank.py,-ledger.py,-schwab.py**: compare known balances with calculated ones and warn about unknown counterparties
- **internal_trasnfer_matching.py,-ledger.py,-wise.py**: pair internal transfers across banks and mark both sides internal
- **wise.py,-normalized_bank.py**: treat each wise currency as one account and label every balance
- **wise.py,-common_transformations.py**: let the newest file win and flag statement rows missing from the transaction history
- **normalized_bank.py**: stop on known balances with missing values or unknown accounts
- **validation.py,-common_transformations.py,-more**: show which rows and files a problem is in
- **settings.py,-validation.py,-more**: validate data with a warning system
- **checks.py,-citi.py,-ing_de.py,-ledger.py,-noramlized_banks.py,-schwab.py,-wise.py**: stop when export columns change
- **etl.py**: add error handling
- **wise.py,-normalized_bank.py,-ledger.py**: show newest trasactions first and seperate wise top-ups from direct external paymetns
- **normalized_bank.py,-wise.py,-schwab.py,-citi.py,-ing_de.py,-ledger.py**: normalize banks with balances and internal transfers
- **ledger.py**: combine all banks into one ledger and mark internal transfers
- **schwab.py,-common_transformation.py**: merge multiple schwab sources
- **schwab.py**: start collecting schwab functionality in its own file
- **extractors.py,-transformers.py,-pyproject.toml**: add schwab banking pdf statement reader
- **tools/,-hooks/,-pyproject.toml**: add pdf obfuscation and refactor so re-use the sensitive data detection logic across both the pre-commit hook and obfuscation logic

### Fix

- **citi.py**: stop reading past the closing balance in citi statements without transactions
- **internal_trasnfer_matching.py,-ledger.py**: stop converted wise top-ups from matching the same transfer twice
- **common_transformations.py,-schwab.py**: stop schwab statements from failing on bracketed amounts and missing types
- **extractors.py,-transformers.py**: remove identity() transformer and fix imports

### Refactor

- **src/**: move institutions, utils and generic validation into their own modules
- **validation,py,-settings.py,-banks**: handle balance gaps as a warning category instead of a per-bank flag
- **etl.py,-loaders.py,-datatypes.py**: write files as part of the plan so each node is computed only once
- **schwab.py,-transformers.py,-extractors.py**: move schwab brokerage to the new design and remove old code
- **schwab.py,-extractors.py,-transformers.py**: remove replaced code
- **wise.py**: consolidate wise to its own file
- **ing_de.py**: move ing de specific transformations to its own file
- **citi.py**: add citi-specific transformations to citi.py
- **schwab.py,-extractors.py**: move banking csv to schwab-specific file
- **schwab**: move schwab pdf statement functionality into schwab-specific files
- **data_pipeline/**: refactor LeafETL and NodeETL to only use ETL
- **data_pipeline/,-etl.py,-datatypes.py,-extractors.py,-loaders.py,-transformers.py**: move core data processing into a new module data_pipeline

## v0.2.0 (2026-11-10)

### Feat

- **extractors.py,-loaders.py**: add internal_counterparties_txt_reader as an extractor and csv_writer as a loader
- **extractors.py**: add schwab_banking_csv_reader as an extractor
- **transformers.py**: add schwab_banking_fuser
- **transformers.py**: add citi transformers plus handle potential duplicate rows in other accounts as well
- **extractors.py**: add citi_banking_csv_reader
- **transformers.py**: add ing_de_fuser
- **transformers.py**: add ing_de_transformer
- **extractors.py**: add ing_de_csv_reader
- **transformers.py**: add wise fuser
- **transformers.py**: add wise transformer
- **extractors.py,-Makefile**: add wise csv extractor plus modify the make lf command to make fix
- **transformers.py**: add schwab_banking_transformer
- **src/**: update the main datatype from polars native lazyframe to a wrapper class called AnnotatedLazyFrame which bundles the lazyframe along with a metadat map
- **transformers.py**: add schwab_brokerage_fuser
- **transformers.py**: add steps to the schwab_brokerage_transformer to convert numerical string values to numerical types
- **transformers.py**: add transformation steps for date column of the schwab brokerage source
- **blocks.py,-fusers.py,-readers.py,-transformer.py,-writers.py**: add initial data pipeline design
- **wiring**: add pyproject.toml, uv.lock, and makefile

### Fix

- **calculate-balances-by-using-the-most-recent-known-account-balance-and-assuming-it-continues-back-in-time-until-an-older-known-account-balance-contradicts-the-current-running-balance**: The newest values are consider more truthful so any discrepencies (which would come from missing data for example) are handeld by accepting the newest known account balance as truth until a contradiction occurs with an older known account balance. At that time, the older known account balance is taken to be correct and continues back in time until the end is reached. If the end is reached while there is balance remaining, the balance is assumed to be zero. Transactions are added at these points to correct the running balance
- **transformers.py,-extractors.py**: add multi-bank fuser and known-balance ETL for sources whose transaction exports don't contain running balances
- **loaders.py,-pyproject.toml**: add cslx_writer as a new loader
- **transformers.py**: maintain order during sorting to keep intra-day transactions in order
- **transformers.py**: stip commas in _convert_usd_string_to_decimal which was formerly dropping values over one thousand

### Refactor

- **extractors.py**: rename schwab_json_reader signature for clarity
- **etl.py,-extractors.py,-loaders.py,-transformers.py,-type_aliases.py,-test_etl.py**: create symmetry between function generators and rename Writer -> Loader and Reader -> Extractor
- **etl.py,-test_etl.py**: rename block to etl (both filename and class)
- **codebase**: convert frame references to lazy_frame references for improved clarity
- **transformers.py,-loaders.py,-extractors.py**: fold fusers.py into transformers.py and convert readers.py to  extractors.py, writers.py to loaders.py
- **readers.py,-writers.py**: update signatures
- **blocks.py,-type_aliases.py**: refactor blocks.py to adhere to SOLID coding principles
- **main.py**: remove main.py
