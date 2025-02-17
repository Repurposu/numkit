import numkit


def test_version_is_a_string():
    assert isinstance(numkit.__version__, str)


def test_version_looks_semverish():
    parts = numkit.__version__.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)
