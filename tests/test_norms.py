import numpy as np
import pytest

from numkit.analysis import norm_1, norm_frobenius, norm_inf


@pytest.fixture
def rect():
    rng = np.random.default_rng(7)
    return rng.standard_normal((5, 3))


def test_frobenius_matches_numpy(rect):
    np.testing.assert_allclose(
        norm_frobenius(rect), np.linalg.norm(rect, "fro")
    )


def test_norm_1_matches_numpy(rect):
    np.testing.assert_allclose(norm_1(rect), np.linalg.norm(rect, 1))


def test_norm_inf_matches_numpy(rect):
    np.testing.assert_allclose(norm_inf(rect), np.linalg.norm(rect, np.inf))


def test_norms_of_known_matrix():
    a = np.array([[1.0, -2.0], [-3.0, 4.0]])
    assert norm_frobenius(a) == pytest.approx(np.sqrt(30.0))
    assert norm_1(a) == pytest.approx(6.0)
    assert norm_inf(a) == pytest.approx(7.0)


def test_norms_reject_vectors():
    with pytest.raises(ValueError):
        norm_frobenius([1.0, 2.0])
    with pytest.raises(ValueError):
        norm_1([1.0, 2.0])
    with pytest.raises(ValueError):
        norm_inf([1.0, 2.0])
