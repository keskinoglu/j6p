# Joe 6-Pack's Financial Analysis Tool

Is it crazy to want your financial information to stay private? I think not.

Wrangle your own finances locally with j6p: financial analysis built by a data scientist
for the pythonically inclined. It currently handles daily spending and income, with investments
[on the way](#the-road-to-v10).

## Usage

Install [uv](https://docs.astral.sh/uv/) and clone this repository. Inside its folder, run:

```bash
uv sync
cp .env.example .env    # set your input and output folders in here
```

1. Copy the files in [templates/](templates/) to your input folder.
2. Add the files you downloaded from your institutions, in one folder per institution.
3. Open [examples/ledger.py](examples/ledger.py) and adjust the folder names. For an
   institution you don't have, delete its block and pass `None` to the ledger. Then run it:

```bash
uv run python examples/ledger.py
```

> [!TIP]
> Keep the original names of files; j6p reads the account number from
> many of them.

Expect warnings and errors on the first run. [Work through them](#how-it-works) and run it
again.

> [!NOTE]
> A run that stops with an error takes much longer than one that finishes. j6p then reruns
> the steps one by one to show you where in the chain the error happened. Don't judge the
> speed by your first runs.

## Architecture

j6p is a tree of small ETL steps (extract, transform, load):

- **Extract:** read a file, or take the tables of the steps before it.
- **Transform:** clean, merge or check them with Polars.
- **Load:** pass the result on, and save it to a file if you want.

Under the hood, the tree builds one long chain of [Polars](https://pola.rs) LazyFrame operations. Running
the last step runs the whole chain, which lets Polars optimize the work before doing it.

This is the tree for a ledger, with ING in detail. Dotted lines are optional files:

```mermaid
flowchart LR
    csv[/Transaction history CSVs/] --> merge[Merge duplicates]
    pdf[/Statement PDFs/] --> merge
    merge --> normalize[Use the same columns<br>and types for every institution]
    merge -.-> merged_file[(ing_de_checking.xlsx)]
    normalize --> balances[Check balances]
    known[/known_balances.csv/] --> balances
    balances --> internal[Name entities and<br>mark internal transfers]
    names[/entities.toml/] --> internal
    internal -.-> normalized_file[(ing_de_normalized.xlsx)]
    internal --> match[Match transfers<br>between institutions]
    others[Other institutions,<br>with similar steps] --> match
    corrections[/manual_corrections.csv/] --> match
    match --> ledger[(ledger.xlsx)]
```

> [!TIP]
> Save only the files you need. To save a table, Polars has to compute it in full at that
> point and can't optimize across it, so every saved file makes the run slower.

## How it works

Getting to a ledger you trust takes a few rounds. j6p does what it can and points out what
it can't resolve. The rest is up to you:

```mermaid
flowchart LR
    add[Add your institution files] --> run[Run j6p]
    run --> inspect[Read the warnings and<br>inspect the saved files]
    inspect --> satisfied{Satisfied?}
    satisfied -- yes --> use[Use the ledger]
    satisfied -- no --> fix[Add missing files or<br>fill in the three files below]
    fix --> run
```

| File | Purpose |
|---|---|
| `entities.toml` | One name for each sender or receiver, however your institutions write it. Mark the internal ones here: your other accounts, those of a spouse, etc. |
| `known_balances.csv` | Balances to add by hand, for when no document provides one. Some transaction histories don't. |
| `manual_corrections.csv` | Manual overrides, and answers for cases j6p can't resolve by itself. |

Each [template](templates/) explains its format.

## Features and principles

**Simplicity**

- Dump in every file you have, overlaps included. j6p merges the duplicates it finds and
  combines their details.
- Build a pipeline from small ETL steps, and run only the last one.
- Get one ledger for all institutions, with standarized columns and vocabulary.

**Validation**

- Check the data at every stage, from the columns in a file to the final balances.
- Choose what each kind of warning does: stop the run, warn or stay silent.
- Get likely internal transfers pointed out, based on amounts and dates.
- Save the table after a main step as Excel, CSV or Parquet and inspect it yourself.
- Override anything by hand. Your decisions are applied again on every run.

**Performance**

- Run everything as one long chain of Polars LazyFrames, so Polars can optimize across
  steps.
- Rerun quickly after every fix.

**Privacy**

- Keep everything on your own computer. j6p needs no bank logins and sends nothing
  anywhere.
- Develop with AI tools using [obfuscated copies](#developing-with-ai-tools) of your
  statements.

## The road to v1.0

| | Accounting | Analysis |
|---|---|---|
| **Personal finance** | ✅ Done | 🚧 In progress |
| **Investments** | ⬜ Planned | ⬜ Planned |

Up next, in roughly this order:

1. Analysis of personal finances
2. Entity matching
3. Accounting for investments
4. Analysis of investments

## Supported documents

| Institution | Account | Document | File type |
|---|---|---|---|
| Charles Schwab | Investor Checking | Transaction history | JSON, CSV |
| Charles Schwab | Investor Checking | Statement | PDF |
| Charles Schwab | Brokerage (reading only) | Transaction history | JSON |
| Citi | Checking | Transaction history | CSV |
| Citi | Checking | Statement | PDF |
| ING Germany | Checking (Girokonto) | Transaction history | CSV |
| ING Germany | Checking (Girokonto) | Statement | PDF |
| Wise | All currencies | Transaction history | CSV |
| Wise | All currencies | Statement | CSV |

## Contributing

Pick whatever fits your time, from easiest to hardest:

1. **Run it on your own files.** [Open an issue](../../issues)
   for anything that doesn't work as expected. Leave out names, account numbers and
   amounts.
2. **Add a document you have or know well.** Each institution has one file in
   [src/j6p/institutions/](src/j6p/institutions/). Use
   [ing_de.py](src/j6p/institutions/ing_de.py) as a guide.
3. **Work on the core:** financial analysis, the data pipeline or performance.

Set up the scan for secrets and personal data once, right after cloning. It then runs
before every commit:

```bash
uv run pre-commit install
```

Stage your changes, then commit with:

```bash
make cz
```

This checks the code and helps you write the commit message. Run `make` to see all
commands. Never commit financial details, obfuscated or real.

### Developing with AI tools

To support a new statement, an AI tool needs to see what one looks like. Make an obfuscated
copy of a real PDF statement on your own computer, and give the AI tool that copy:

```bash
uv run python -m tools.obfuscation statement.pdf
```

This writes `statement.obfuscated.pdf`. Open it and check that nothing sensitive is left
before you use it.

## License

[GPL-3.0](LICENSE)

> [!WARNING]
> **Disclaimer:** This is a personal project. It is not affiliated with, endorsed by or
> sponsored by any financial institution named here, or by any current or former client
> or employer of the author. All product and company names belong to their respective owners.

> [!WARNING]
> **AI disclaimer:** AI tools were used in the development of this project. Check that the
> results are correct before making any financial decisions. j6p comes without warranty and
> is not financial, tax or legal advice.
