import os
import sys

# allow running as `python examples/<name>.py` from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Fit a cubic polynomial to noisy samples of a known curve.

Demonstrates least squares fitting with `numkit.lstsq.polyfit`, using
the QR-based solver under the hood.
"""

import numpy as np

from numkit.lstsq import polyfit


def main():
    rng = np.random.default_rng(0)
    x = np.linspace(-2.0, 2.0, 40)
    true = np.array([-1.0, 0.5, 1.5, -0.5])  # ascending powers
    y = true[0] + x * (true[1] + x * (true[2] + x * true[3]))
    y += 0.1 * rng.standard_normal(x.size)

    result = polyfit(x, y, 3)
    print("true coefficients :", true)
    print("fitted            :", np.round(result.x, 4))
    print(f"residual norm     : {result.residual_norm:.4f}")
    print(f"rank              : {result.rank}")


if __name__ == "__main__":
    main()
