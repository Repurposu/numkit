"""Utility helpers: input validation and test-matrix builders."""

from .matrices import hilbert
from .validation import (
    as_float_array,
    require_same_rows,
    require_square,
    require_vector,
)

__all__ = [
    "as_float_array",
    "hilbert",
    "require_same_rows",
    "require_square",
    "require_vector",
]
