"""Smoke tests: the example and benchmark modules must run cleanly."""

import importlib.util
import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

EXAMPLES = [
    "hilbert_condition.py",
    "pagerank.py",
    "pca_svd.py",
    "poisson_cg.py",
    "polyfit_demo.py",
]

BENCHMARKS = [
    "bench.bench_direct",
    "bench.bench_iterative",
    "bench.bench_lstsq",
    "bench.bench_qr",
]


def _load_example(name):
    path = REPO_ROOT / "examples" / name
    spec = importlib.util.spec_from_file_location(
        "example_" + name[:-3], path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_examples_run():
    for name in EXAMPLES:
        module = _load_example(name)
        module.main()  # must not raise


def test_benchmark_modules_expose_main():
    import importlib

    for name in BENCHMARKS:
        module = importlib.import_module(name)
        assert callable(module.main)
