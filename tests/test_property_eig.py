"""Property-based tests for the symmetric eigensolver."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from numkit.linalg import eigh


@settings(max_examples=25, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_eigh_reconstructs_symmetric_matrices(n, seed):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, n))
    # well-separated spectrum keeps inverse iteration unambiguous
    a = m + m.T + 3.0 * n * np.eye(n)
    eigvals, eigvecs = eigh(a)
    np.testing.assert_allclose(
        eigvecs @ np.diag(eigvals) @ eigvecs.T, a, atol=1e-6
    )


@settings(max_examples=25, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_eigh_values_match_numpy(n, seed):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, n))
    a = m + m.T
    eigvals, _ = eigh(a)
    np.testing.assert_allclose(eigvals, np.linalg.eigvalsh(a), atol=1e-8)
