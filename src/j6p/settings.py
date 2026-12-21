import warnings
from dataclasses import dataclass

import polars as pl

from j6p.validation import MissingBalance, SourcesDisagree, UnknownType, UnusedFiles

ERROR = "error"
WARN = "default"  # print once
IGNORE = "ignore"


@dataclass(frozen=True, kw_only=True)
class Settings:
    polars_engine: str = "in-memory"  # default for small datasets
    unused_files: str = WARN
    unknown_types: str = WARN
    sources_disagree: str = WARN
    missing_balances: str = WARN

    def apply(self) -> None:
        pl.Config.set_engine_affinity(self.polars_engine)
        warnings.simplefilter(self.unused_files, UnusedFiles)
        warnings.simplefilter(self.unknown_types, UnknownType)
        warnings.simplefilter(self.sources_disagree, SourcesDisagree)
        warnings.simplefilter(self.missing_balances, MissingBalance)
        warnings.formatwarning = lambda message, *_: f"Warning: {message}\n"
