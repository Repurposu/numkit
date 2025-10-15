import os
import sys

# allow running as `python examples/<name>.py` from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Principal component analysis via the SVD.

Generates a cloud of 2D points stretched along a tilted axis with small
isotropic noise, centers it, and reads the principal directions off the
right singular vectors. The ratio of squared singular values measures
how much of the variance each direction explains.
"""

import numpy as np

from numkit.linalg import svd


def main():
    rng = np.random.default_rng(1)
    n_points = 300
    direction = np.array([3.0, 1.0])
    scores = rng.standard_normal(n_points)
    data = np.outer(scores, direction) + 0.3 * rng.standard_normal(
        (n_points, 2)
    )

    centered = data - data.mean(axis=0)
    _, s, vt = svd(centered)

    explained = s**2 / np.sum(s**2)
    print("singular values        :", np.round(s, 3))
    print("explained variance     :", np.round(explained, 4))
    print("first principal axis   :", np.round(vt[0], 4))
    expected = direction / np.linalg.norm(direction)
    print("true axis (normalized) :", np.round(expected, 4))


if __name__ == "__main__":
    main()
