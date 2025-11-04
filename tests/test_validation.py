import numpy as np
import pytest

from numkit.utils import (
    as_float_array,
    require_same_rows,
    require_square,
    require_vector,
)


def test_as_float_array_converts_lists():
    out = as_float_array([[1, 2], [3, 4]])
    assert isinstance(out, np.ndarray)
    assert out.dtype == float
    assert out.shape == (2, 2)


def test_as_float_array_rejects_wrong_ndim():
    with pytest.raises(ValueError, match="2-dimensional"):
        as_float_array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="1-dimensional"):
        as_float_array([[1.0]], ndim=1)


def test_as_float_array_keeps_name_in_message():
    with pytest.raises(ValueError, match="M must be"):
        as_float_array([1.0], name="M")


def test_require_square_accepts_square():
    a = require_square(np.eye(3))
    assert a.shape == (3, 3)


def test_require_square_rejects_rectangular():
    with pytest.raises(ValueError, match="square"):
        require_square(np.ones((2, 3)))


def test_require_vector_checks_length():
    b = require_vector([1.0, 2.0], size=2)
    assert b.shape == (2,)
    with pytest.raises(ValueError, match="length 3"):
        require_vector([1.0, 2.0], size=3)


def test_require_vector_rejects_matrices():
    with pytest.raises(ValueError, match="1-dimensional"):
        require_vector(np.ones((2, 2)))


def test_require_same_rows_passes_and_fails():
    a = np.ones((3, 2))
    require_same_rows(a, np.ones(3))
    with pytest.raises(ValueError, match="rows"):
        require_same_rows(a, np.ones(2))


def test_require_symmetric_accepts_symmetric():
    from numkit.utils import require_symmetric

    a = np.array([[2.0, 1.0], [1.0, 3.0]])
    np.testing.assert_allclose(require_symmetric(a), a)


def test_require_symmetric_rejects_nonsymmetric():
    from numkit.utils import require_symmetric

    with pytest.raises(ValueError, match="symmetric"):
        require_symmetric(np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_require_symmetric_rejects_rectangular():
    from numkit.utils import require_symmetric

    with pytest.raises(ValueError, match="square"):
        require_symmetric(np.ones((2, 3)))
