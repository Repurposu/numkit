"""Shared result object for all iterative solvers."""

from dataclasses import dataclass, field

import numpy as np

__all__ = ["IterativeResult"]


@dataclass
class IterativeResult:
    """Outcome of an iterative solver run.

    Attributes
    ----------
    x : numpy.ndarray
        Best iterate found.
    converged : bool
        Whether the stopping criterion was met within ``max_iter``.
    iterations : int
        Number of iterations performed.
    residual_history : list of float
        Residual norm ``||b - A x_k||`` of every iterate, starting with
        the initial guess. Its length is ``iterations + 1``.
    """

    x: np.ndarray
    converged: bool
    iterations: int
    residual_history: list = field(default_factory=list)
