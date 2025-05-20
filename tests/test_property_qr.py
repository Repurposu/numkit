"""Property-based tests for QR factorizations."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from numkit.linalg import gram_schmidt, householder_qr


@settings(max_examples=30, deadline=None)
@given(
    m=st.integers(min_value=1, max_value=7),
    n=st.integers(min_value=1, max_value=7),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_householder_reduced_is_valid_qr(m, n, seed):
    if m < n:
        return  # only tall or square shapes are supported
    a = np.random.default_rng(seed).standard_normal((m, n))
    q, r = householder_qr(a)
    assert q.shape == (m, n)
    assert r.shape == (n, n)
    np.testing.assert_allclose(q.T @ q, np.eye(n), atol=1e-11)
    np.testing.assert_allclose(q @ r, a, atol=1e-11)


@settings(max_examples=30, deadline=None)
@given(
    m=st.integers(min_value=1, max_value=7),
    n=st.integers(min_value=1, max_value=7),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_modified_gram_schmidt_is_valid_qr(m, n, seed):
    if m < n:
        return
    a = np.random.default_rng(seed).standard_normal((m, n))
    q, r = gram_schmidt(a, method="modified")
    np.testing.assert_allclose(q.T @ q, np.eye(n), atol=1e-10)
    np.testing.assert_allclose(q @ r, a, atol=1e-10)


@settings(max_examples=25, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_householder_r_is_exactly_trapezoidal(n, seed):
    m = n + 2
    a = np.random.default_rng(seed).standard_normal((m, n))
    _, r = householder_qr(a, mode="full")
    assert np.all(np.tril(r, k=-1) == 0.0)
