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
        annotated_lazy_frame = self.run()
        data_frame = annotated_lazy_frame.lazy_frame.collect()
        annotated_data_frame = AnnotatedDataFrame(
            data_frame=data_frame,
            annotations=annotated_lazy_frame.annotations,
        )
        return annotated_data_frame
