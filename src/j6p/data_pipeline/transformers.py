"""Transformers: factories for annotated-lazy-frame transformations injected into ETLs.

Two kinds live here, split by section:

- **1 -> 1** transformers (`Transformer`): AnnotatedLazyFrame -> AnnotatedLazyFrame.
  Used as a `LeafETL.transformer` (see `j6p.data_pipeline.etl`).
- **N -> 1** fusion transformers (`Fuser`): a list of AnnotatedLazyFrames -> one
  AnnotatedLazyFrame — i.e. how multiple annotated lazy frames are joined. Used as a
  `NodeETL.transformer`.

A fuser is essentially a transformer; both are kept in this one module, the
section comments making the 1->1 vs N->1 distinction explicit. Each factory
returns a closure named `transformer`.
"""

from .datatypes import AnnotatedLazyFrame, Transformer

# ---- 1 -> 1 transformers ----


def identity() -> Transformer:
    """Return the 1 -> 1 no-op: the annotated lazy frame unchanged."""

    def transformer(annotated_lazy_frame: AnnotatedLazyFrame) -> AnnotatedLazyFrame:
        return annotated_lazy_frame

    return transformer


# ---- N -> 1 fusion transformers ----
