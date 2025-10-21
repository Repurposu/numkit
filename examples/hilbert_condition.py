import os
import sys

# allow running as `python examples/<name>.py` from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Condition number growth in Hilbert matrices.

Hilbert matrices are symmetric positive definite but their condition
number explodes with the size. This script prints the growth and shows
what it means in practice: solving a Hilbert system loses digits of
accuracy even with a backward-stable method.
"""

import numpy as np

from numkit.analysis import cond
from numkit.linalg import qr_solve
from numkit.utils import hilbert


def main():
    print(" n   cond_2(hilbert(n))")
    for n in range(2, 13):
        print(f"{n:2d}   {cond(hilbert(n)):.3e}")

    print()
    n = 8
    a = hilbert(n)
    x_true = np.ones(n)
    b = a @ x_true
    x = qr_solve(a, b)
    rel_error = np.linalg.norm(x - x_true) / np.linalg.norm(x_true)
    residual = np.linalg.norm(b - a @ x) / np.linalg.norm(b)
    print(f"solving an {n} x {n} Hilbert system (true solution all ones):")
    print(f"  relative error in x : {rel_error:.3e}")
    print(f"  relative residual   : {residual:.3e}")
    print("The small residual with a large error is the signature of an")
    print("ill-conditioned system: the equations are nearly redundant.")


if __name__ == "__main__":
    main()
