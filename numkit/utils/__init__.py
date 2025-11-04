"""Utility helpers: input validation and test-matrix builders."""

from .matrices import hilbert, random_spd, tridiag, vandermonde
from .validation import (
    as_float_array,
    require_same_rows,
    require_square,
    require_symmetric,
    require_vector,
)

__all__ = [
    "as_float_array",
    "hilbert",
    "random_spd",
    "require_same_rows",
    "require_square",
    "require_symmetric",
    "require_vector",
    "tridiag",
    "vandermonde",
]
