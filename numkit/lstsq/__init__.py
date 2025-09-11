"""Least squares fitting.

When a linear system has more equations than unknowns it usually has no
exact solution; least squares picks the ``x`` that makes the residual
``b - A x`` as small as possible in the 2-norm. This subpackage provides
several routes to that minimizer with different stability/cost tradeoffs.
"""

from .least_squares import (
    LstsqResult,
    lstsq_normal,
    lstsq_qr,
    lstsq_svd,
    polyfit,
)

__all__ = [
    "LstsqResult",
    "lstsq_normal",
    "lstsq_qr",
    "lstsq_svd",
    "polyfit",
]
