"""Builders for classic test matrices."""

import numpy as np

__all__ = ["hilbert", "random_spd", "tridiag", "vandermonde"]


def _require_integer_size(value, name="n", minimum=1):
    """Check that ``value`` is an integer at least ``minimum``.

    ``numpy.arange`` silently truncates fractional bounds, which would
    turn ``hilbert(2.5)`` into a 3x3 matrix without complaint.
    """
    if not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(
            f"{name} must be at least {minimum}, got {value}"
        )


def hilbert(n):
    """Return the ``n x n`` Hilbert matrix.

    The Hilbert matrix has entries ``H[i, j] = 1 / (i + j + 1)`` using
    zero-based indices. It is symmetric positive definite but notoriously
    ill-conditioned, which makes it a standard stress test for numerical
    algorithms.

    Parameters
    ----------
    n : int
        Size of the matrix.

    Returns
    -------
    numpy.ndarray
        The ``n x n`` Hilbert matrix.
    """
    _require_integer_size(n)
    k = np.arange(n)
    return 1.0 / (k[:, None] + k[None, :] + 1)


def vandermonde(x, degree):
    """Return the Vandermonde matrix for polynomial fitting.

    Column ``j`` contains ``x ** j``, so the columns run from the constant
    term up to ``x ** degree``. This is the transpose ordering of
    ``numpy.vander``'s default, chosen so that a coefficient vector ``c``
    satisfies ``V @ c == polyval`` evaluated in ascending powers.

    Parameters
    ----------
    x : array_like
        Sample points.
    degree : int
        Maximum polynomial degree; the result has ``degree + 1`` columns.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(len(x), degree + 1)``.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {x.shape}")
    _require_integer_size(degree, name="degree", minimum=0)
    powers = np.arange(degree + 1)
    return x[:, None] ** powers[None, :]


def tridiag(lower, diag, upper):
    """Build a dense tridiagonal matrix from its three diagonals.

    Parameters
    ----------
    lower : float or array_like
        Subdiagonal entries. A scalar is broadcast to all positions.
        If an array, it must have length ``len(diag) - 1``.
    diag : array_like
        Main diagonal entries.
    upper : float or array_like
        Superdiagonal entries, with the same rules as ``lower``.

    Returns
    -------
    numpy.ndarray
        Dense tridiagonal matrix of shape ``(len(diag), len(diag))``.
    """
    diag = np.asarray(diag, dtype=float)
    if diag.ndim != 1 or diag.size == 0:
        raise ValueError("diag must be a non-empty 1-D array")
    n = diag.size

    def _side(entries, expected):
        entries = np.asarray(entries, dtype=float)
        if entries.ndim == 0:
            return np.full(expected, float(entries))
        if entries.shape != (expected,):
            raise ValueError(
                f"off-diagonal must be scalar or have length {expected}, "
                f"got shape {entries.shape}"
            )
        return entries

    lower = _side(lower, n - 1)
    upper = _side(upper, n - 1)
    out = np.diag(diag)
    if n > 1:
        out += np.diag(lower, k=-1) + np.diag(upper, k=1)
    return out


def random_spd(n, rng=None, margin=1.0):
    """Return a random symmetric positive definite matrix.

    The matrix is built as ``M @ M.T / n + margin * I`` where ``M`` has
    standard normal entries. The scaled Gram term is positive semidefinite
    and the ``margin * I`` shift pushes every eigenvalue above ``margin``,
    so the result is SPD by construction.

    Parameters
    ----------
    n : int
        Size of the matrix.
    rng : numpy.random.Generator or int, optional
        Random generator or seed for reproducible output.
    margin : float, optional
        Lower bound on the eigenvalues (default 1.0).

    Returns
    -------
    numpy.ndarray
        A symmetric positive definite ``n x n`` matrix.
    """
    _require_integer_size(n)
    rng = np.random.default_rng(rng)
    m = rng.standard_normal((n, n))
    return (m @ m.T) / n + margin * np.eye(n)
