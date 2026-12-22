import warnings
from dataclasses import dataclass
from typing import Literal

import polars as pl

from j6p.validation import (
    BalanceGap,
    MissingData,
    SourcesDisagree,
    UnknownType,
    UnusedFiles,
)

type Action = Literal["error", "warn", "ignore"]

# "default" is Python's word for printing a warning once.
_PYTHON_ACTIONS = {"error": "error", "warn": "default", "ignore": "ignore"}


@dataclass(frozen=True, kw_only=True)
class Settings:
    polars_engine: str = "in-memory"  # default for small datasets
    unused_files: Action = "warn"
    unknown_types: Action = "warn"
    sources_disagree: Action = "warn"
    missing_data: Action = "warn"
    balance_gaps: Action = "warn"

    def apply(self) -> None:
        pl.Config.set_engine_affinity(self.polars_engine)
        warnings.simplefilter(_PYTHON_ACTIONS[self.unused_files], UnusedFiles)
        warnings.simplefilter(_PYTHON_ACTIONS[self.unknown_types], UnknownType)
        warnings.simplefilter(_PYTHON_ACTIONS[self.sources_disagree], SourcesDisagree)
        warnings.simplefilter(_PYTHON_ACTIONS[self.missing_data], MissingData)
        warnings.simplefilter(_PYTHON_ACTIONS[self.balance_gaps], BalanceGap)
        warnings.formatwarning = lambda message, *_: f"Warning: {message}\n"
