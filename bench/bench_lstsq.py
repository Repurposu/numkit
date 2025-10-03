"""Compare the least squares methods against NumPy.

Run from the repository root:

    python bench/bench_lstsq.py
"""

import os
import sys

# allow running as `python bench/bench_*.py` from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from bench.timing import print_table, time_fn
from numkit.lstsq import lstsq_normal, lstsq_qr, lstsq_svd
from numkit.utils import vandermonde

SHAPES = ((100, 4), (400, 6), (800, 8))
REPEAT = 3


def main():
    rows = []
    for m, n in SHAPES:
        rng = np.random.default_rng(0)
        # Vandermonde systems resemble polynomial fitting workloads
        a = vandermonde(np.linspace(0.0, 1.0, m), n - 1)
        b = rng.standard_normal(m)
        rows.append(
            [
                f"{m} x {n}",
                f"{time_fn(lstsq_normal, a, b, repeat=REPEAT) * 1e3:.2f}",
                f"{time_fn(lstsq_qr, a, b, repeat=REPEAT) * 1e3:.2f}",
                f"{time_fn(lstsq_svd, a, b, repeat=REPEAT) * 1e3:.2f}",
                f"{time_fn(np.linalg.lstsq, a, b, rcond=None, repeat=REPEAT) * 1e3:.2f}",
            ]
        )
    print_table(
        "Least squares on Vandermonde systems (median ms)",
        ["shape", "normal eqs", "QR", "SVD", "numpy"],
        rows,
    )


if __name__ == "__main__":
    main()
