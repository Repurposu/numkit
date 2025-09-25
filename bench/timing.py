"""Small timing harness shared by the benchmark scripts.

Nothing fancy: run each callable several times and report the median.
The median is more robust than the mean against background load, and
best-of timing would hide variability that matters for comparisons.
"""

import statistics
import time

__all__ = ["print_table", "time_fn"]


def time_fn(fn, *args, repeat=5, **kwargs):
    """Time ``fn(*args, **kwargs)`` and return the median of ``repeat``
    runs in seconds."""
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn(*args, **kwargs)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def print_table(title, headers, rows):
    """Print a simple fixed-width table.

    Parameters
    ----------
    title : str
        Heading printed above the table.
    headers : sequence of str
        Column headings.
    rows : sequence of sequence
        One row per line; every entry is rendered with ``str``.
    """
    rows = [[str(cell) for cell in row] for row in rows]
    widths = [
        max(len(h), *(len(r[i]) for r in rows)) if rows else len(h)
        for i, h in enumerate(headers)
    ]

    def fmt(cells):
        return "  ".join(cell.ljust(w) for cell, w in zip(cells, widths))

    print()
    print(title)
    print("-" * len(title))
    print(fmt(headers))
    for row in rows:
        print(fmt(row))
