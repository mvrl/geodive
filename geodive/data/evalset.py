"""Re-export the evaluation-set surface under its historical Dense-20K names."""

from geodive.data.gallery import (
    EvalSet as Dense20KEvalSet,
    ImageQuery,
    build_evalset as build_dense20k_evalset,
    build_smoke_evalset,
    load_tiled_imagery as load_dense20k_imagery,
)

__all__ = [
    "Dense20KEvalSet", "ImageQuery", "build_dense20k_evalset",
    "build_smoke_evalset", "load_dense20k_imagery",
]
