"""numkit: a numerical linear algebra toolkit built on NumPy.

The goal of this project is to implement the workhorse algorithms of
numerical linear algebra -- factorizations, linear solvers, least squares,
eigenvalues and singular values -- in readable Python, with enough tests
to trust the results. It started as a study companion for a graduate
numerical analysis course and grew into a small library.
"""

__version__ = "0.1.0"

from numkit import analysis, linalg, lstsq, solvers, utils
from numkit.linalg import determinant
from numkit.utils import require_square, require_vector

__all__ = [
    "__version__",
    "analysis",
    "determinant",
    "linalg",
    "lstsq",
    "solve",
    "solvers",
    "utils",
]


def solve(a, b, assume="auto"):
    """Solve ``A x = b``, choosing a factorization by structure.

    This is the recommended entry point when you just want the answer:
    symmetric matrices are routed through Cholesky (twice as fast as LU)
    with an LU fallback, everything else goes through LU with partial
    pivoting.

    Parameters
    ----------
    a : array_like
        Square coefficient matrix.
    b : array_like
        Right-hand side vector.
    assume : {"auto", "spd", "general"}, optional
        ``"spd"`` forces Cholesky and raises if the matrix is not
        symmetric positive definite. ``"general"`` forces LU. ``"auto"``
        (default) tries Cholesky for symmetric matrices and falls back
        to LU when the factorization reveals the matrix is not positive
        definite.

    Returns
    -------
    numpy.ndarray
        Solution vector ``x``.
    """
    import numpy as np

    from numkit.linalg import cholesky, cholesky_solve
    from numkit.linalg import solve as lu_based_solve

    a = require_square(a)
    b = require_vector(b, size=a.shape[0])
    if assume == "spd":
        return cholesky_solve(cholesky(a), b)
    if assume == "general":
        return lu_based_solve(a, b)
    if assume != "auto":
        raise ValueError(f"unknown assumption {assume!r}")
    if np.allclose(a, a.T, rtol=1e-10, atol=1e-12):
        try:
            return cholesky_solve(cholesky(a), b)
        except np.linalg.LinAlgError:
            pass
    return lu_based_solve(a, b)
