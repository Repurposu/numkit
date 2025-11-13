# Contributing to numkit

numkit is a learning project first: the goal is code that is correct
*and* readable. If you would like to contribute, here is how to get
set up and what conventions the codebase follows.

## Setup

```bash
git clone https://github.com/Repurposu/numkit.git
cd numkit
pip install -e ".[test]"
python -m pytest
```

The suite must stay green; it runs in a couple of seconds, so please
run it before pushing.

## Conventions

- **NumPy only.** The library depends on nothing but NumPy. Test code
  additionally uses pytest and hypothesis.
- **NumPy-style docstrings** with Parameters/Returns/Raises sections.
  Most public functions also explain *why* the algorithm works the way
  it does, or when to prefer an alternative.
- **Validation up front.** Public functions coerce inputs with the
  helpers in `numkit.utils.validation` and raise `ValueError` for bad
  shapes, `numpy.linalg.LinAlgError` for numerical failures.
- **Conventional commits** (`feat(linalg): ...`, `fix(solvers): ...`,
  `test:`, `docs:`, `refactor:`). Small, focused commits are preferred.

## Adding an algorithm

1. Put the implementation in the matching subpackage
   (`numkit.linalg` for factorizations, `numkit.solvers` for iterative
   methods, `numkit.lstsq` for fitting).
2. Export it from the subpackage `__init__.py` and list it in
   `__all__`.
3. Write example-based tests *and*, where the property is worth stating,
   a hypothesis property test (see `tests/test_property_*.py`).
4. Compare against `numpy.linalg` where a reference exists.
5. Mention the new entry point in the README table and add a changelog
   entry.

## Ideas

Open issues are tracked in the repository issue tracker; items tagged
`good first issue` are deliberately self-contained.
