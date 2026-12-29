import warnings
from dataclasses import dataclass
from typing import Literal

import polars as pl

from j6p.data_pipeline.validation import MissingData, SourcesDisagree, UnusedFiles
from j6p.validation_categories import (
    BalanceGap,
    LikelyInternalTransfer,
    ReturnedPayment,
    SeveralEntities,
    UnknownType,
)

type Action = Literal["error", "warn", "ignore"]

# "default" is Python's word for printing a warning once.
_PYTHON_ACTIONS = {"error": "error", "warn": "default", "ignore": "ignore"}


@dataclass(frozen=True, kw_only=True)
class Settings:
    polars_engine: str = "in-memory"  # for small datasets
    unused_files: Action = "warn"
    unknown_types: Action = "warn"
    sources_disagree: Action = "warn"
    missing_data: Action = "warn"
    balance_gaps: Action = "warn"
    several_entities: Action = "warn"
    likely_internal_transfers: Action = "warn"
    returned_payments: Action = "warn"

    def apply(self) -> None:
        pl.Config.set_engine_affinity(self.polars_engine)
        warnings.simplefilter(_PYTHON_ACTIONS[self.unused_files], UnusedFiles)
        warnings.simplefilter(_PYTHON_ACTIONS[self.unknown_types], UnknownType)
        warnings.simplefilter(_PYTHON_ACTIONS[self.sources_disagree], SourcesDisagree)
        warnings.simplefilter(_PYTHON_ACTIONS[self.missing_data], MissingData)
        warnings.simplefilter(_PYTHON_ACTIONS[self.balance_gaps], BalanceGap)
        warnings.simplefilter(_PYTHON_ACTIONS[self.several_entities], SeveralEntities)
        warnings.simplefilter(
            _PYTHON_ACTIONS[self.likely_internal_transfers], LikelyInternalTransfer
        )
        warnings.simplefilter(_PYTHON_ACTIONS[self.returned_payments], ReturnedPayment)
        warnings.formatwarning = lambda message, *_: f"Warning: {message}\n"
