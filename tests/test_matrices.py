import numpy as np
import pytest

from numkit.utils import hilbert


def test_hilbert_shape():
    assert hilbert(1).shape == (1, 1)
    assert hilbert(5).shape == (5, 5)


def test_hilbert_entries():
    h = hilbert(4)
    assert h[0, 0] == pytest.approx(1.0)
    assert h[0, 1] == pytest.approx(0.5)
    assert h[2, 3] == pytest.approx(1.0 / 6.0)


def test_hilbert_is_symmetric():
    h = hilbert(6)
    np.testing.assert_allclose(h, h.T)


def test_hilbert_rejects_bad_size():
    with pytest.raises(ValueError):
        hilbert(0)
    with pytest.raises(ValueError):
        hilbert(-2)
