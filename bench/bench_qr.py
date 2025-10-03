"""Compare the QR factorization variants against NumPy.

Run from the repository root:

    python bench/bench_qr.py
"""

import os
import sys

# allow running as `python bench/bench_*.py` from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from bench.timing import print_table, time_fn
from numkit.linalg import gram_schmidt, householder_qr

SIZES = (20, 50, 100)
REPEAT = 3


def main():
    rows = []
    for n in SIZES:
        rng = np.random.default_rng(0)
        a = rng.standard_normal((n, n))
        rows.append(
            [
                n,
                f"{time_fn(gram_schmidt, a, method='classical', repeat=REPEAT) * 1e3:.2f}",
                f"{time_fn(gram_schmidt, a, method='modified', repeat=REPEAT) * 1e3:.2f}",
                f"{time_fn(householder_qr, a, repeat=REPEAT) * 1e3:.2f}",
                f"{time_fn(np.linalg.qr, a, repeat=REPEAT) * 1e3:.2f}",
            ]
        )
    print_table(
        "QR factorizations of square matrices (median ms)",
        ["n", "gram-schmidt", "modified gs", "householder", "numpy"],
        rows,
    )


if __name__ == "__main__":
    main()
