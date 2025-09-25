"""Compare the direct solvers against NumPy on SPD systems.

Run from the repository root:

    python bench/bench_direct.py
"""

import os
import sys

# allow running as `python bench/bench_*.py` from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from bench.timing import print_table, time_fn
from numkit.linalg import cholesky, cholesky_solve, qr_solve, solve
from numkit.utils import random_spd

SIZES = (50, 100, 200)
REPEAT = 3


def _numpy_solve(a, b):
    return np.linalg.solve(a, b)


def _lu(a, b):
    return solve(a, b)


def _chol(a, b):
    return cholesky_solve(cholesky(a), b)


def _qr(a, b):
    return qr_solve(a, b)


def main():
    rows = []
    for n in SIZES:
        a = random_spd(n, rng=1)
        b = np.ones(n)
        rows.append(
            [
                n,
                f"{time_fn(_numpy_solve, a, b, repeat=REPEAT) * 1e3:.2f}",
                f"{time_fn(_lu, a, b, repeat=REPEAT) * 1e3:.2f}",
                f"{time_fn(_chol, a, b, repeat=REPEAT) * 1e3:.2f}",
                f"{time_fn(_qr, a, b, repeat=REPEAT) * 1e3:.2f}",
            ]
        )
    print_table(
        "Direct solvers on SPD systems (median ms)",
        ["n", "numpy", "numkit LU", "numkit Cholesky", "numkit QR"],
        rows,
    )


if __name__ == "__main__":
    main()
