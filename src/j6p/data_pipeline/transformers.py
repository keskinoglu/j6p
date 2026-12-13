"""Transformers: factories for annotated-lazy-frame transformations injected into ETLs.

A `Transformer` is the `transformer` of an `ETL` (see `j6p.data_pipeline.etl`). It
takes one or more annotated lazy frames, each under its input's name, and returns
one. Each factory returns a closure named `transformer`.
"""

import polars as pl

from .datatypes import AnnotatedLazyFrame, Transformer


def identity() -> Transformer:
    """Return the 1 -> 1 no-op: the annotated lazy frame unchanged."""

    def transformer(annotated_lazy_frame: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
        return annotated_lazy_frame

    return transformer


def stack() -> Transformer:
    """Return the N -> 1 transformer that stacks inputs sharing one schema."""

    def transformer(**children: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
        stacked_lazy_frame = pl.concat(
            [child.lazy_frame for child in children.values()]
        )

        annotations = {
            "children": {name: child.annotations for name, child in children.items()}
        }
        annotated_lazy_frame = AnnotatedLazyFrame(
            lazy_frame=stacked_lazy_frame, annotations=annotations
        )
        return annotated_lazy_frame

    return transformer
