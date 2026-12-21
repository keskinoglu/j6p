"""The ETL tree: a data pipeline shaped as a tree of ETL nodes.

Each `ETL` is one node in the tree and runs an ETL — extract, transform, load
— always returning an annotated lazy frame (the load step may be a no-op; see
`j6p.data_pipeline.loaders.return_only`).

A node's inputs are named extractors. An extractor is either a reader (see
`j6p.data_pipeline.extractors`) or another `ETL`, so nodes nest to any depth: the
leaves read the raw sources and each tier above combines the tier below it, up
to a single root.

The transformer receives each extracted frame as a keyword argument under its
input's name, so its parameters state which inputs it takes.
"""

import inspect
from collections.abc import Mapping

import polars as pl

from .datatypes import (
    AnnotatedDataFrame,
    AnnotatedLazyFrame,
    Extractor,
    Loader,
    Transformer,
)


class ETL:
    """One node in the ETL tree: runs an ETL and returns an annotated lazy frame."""

    def __init__(
        self,
        *,
        extractors: Mapping[str, Extractor],
        transformer: Transformer,
        loader: Loader,
    ) -> None:
        inspect.signature(transformer).bind(**extractors)

        self._extractors = extractors
        self._transformer = transformer
        self._loader = loader

    def run(self) -> AnnotatedLazyFrame:
        extracted = {name: extractor() for name, extractor in self._extractors.items()}
        transformed = self._transformer(**extracted)
        return self._loader(transformed)

    __call__ = run

    def collect(self) -> AnnotatedDataFrame:
        try:
            annotated_lazy_frame = self.run()
            data_frame = annotated_lazy_frame.lazy_frame.collect()
        except Exception as error:
            self._raise_error_of_failing_child()
            error.add_note(f"Failed in: {self._transformer.__qualname__.split('.')[0]}")
            if pl.Config.state().get("POLARS_ENGINE_AFFINITY") != "in-memory":
                error.add_note(
                    "Warning: names in this error may be Polars' own. To see the real "
                    'ones, run pl.Config.set_engine_affinity("in-memory") first.'
                )
            raise
        annotated_data_frame = AnnotatedDataFrame(
            data_frame=data_frame,
            annotations=annotated_lazy_frame.annotations,
        )
        return annotated_data_frame

    def _raise_error_of_failing_child(self) -> None:
        step = self._transformer.__qualname__.split(".")[0]
        for name, extractor in self._extractors.items():
            if isinstance(extractor, ETL):
                try:
                    extractor.collect()
                except Exception as error:
                    error.add_note(f"  used as {name!r} in: {step}")
                    raise error from None
