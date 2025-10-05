"""Property-based tests linking the SVD to eigendecompositions.

The singular values of ``A`` are the square roots of the eigenvalues of
``A^T A`` (and of ``A A^T``). That identity makes a strong cross-check
between two independently implemented algorithms.
"""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from numkit.linalg import eigh, svd


@settings(max_examples=20, deadline=None)
@given(
    m=st.integers(min_value=1, max_value=6),
    n=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_singular_values_are_sqrt_of_gram_eigenvalues(m, n, seed):
    a = np.random.default_rng(seed).standard_normal((m, n))
    _, s, _ = svd(a)
    gram = a.T @ a
    eigvals, _ = eigh(gram)
    # A^T A has n eigenvalues; only min(m, n) of them map to singular
    # values of A when the matrix is wide
    k = min(m, n)
    expected = np.sqrt(np.maximum(eigvals, 0.0))[::-1][:k]
    np.testing.assert_allclose(s, expected, atol=1e-8)


@settings(max_examples=20, deadline=None)
@given(
    m=st.integers(min_value=1, max_value=6),
    n=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_svd_reconstruction_property(m, n, seed):
    a = np.random.default_rng(seed).standard_normal((m, n))
    u, s, vt = svd(a)
    np.testing.assert_allclose(u @ np.diag(s) @ vt, a, atol=1e-10)
