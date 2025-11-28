"""Matrix analysis: norms, condition numbers and rank estimation.

Everything in this subpackage is about questions you should ask a matrix
*before* solving anything with it: how big is it (norms), how close to
singular is it (condition number), and how many degrees of freedom does it
really have (numerical rank).
"""

from .condition import cond, rank, singular_value_tol, spectral_radius
from .norms import norm_1, norm_2, norm_frobenius, norm_inf

__all__ = [
    "cond",
    "norm_1",
    "norm_2",
    "norm_frobenius",
    "norm_inf",
    "rank",
    "singular_value_tol",
    "spectral_radius",
]
