# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""pytest imports a test file outside a package under its bare file name, so two such files with one name stop the
whole collection ("import file mismatch"), and with it every CI job that collects both."""

import collections
import pathlib

TESTS = pathlib.Path(__file__).parent


def module_name(path: pathlib.Path) -> str:
    """The name pytest's default import mode gives ``path``: its stem, prefixed by every enclosing package."""
    parts = [path.stem]
    folder = path.parent
    while (folder / "__init__.py").exists():
        parts.insert(0, folder.name)
        folder = folder.parent
    return ".".join(parts)


def test_test_module_names_are_unique():
    files = [p for p in TESTS.rglob("*.py") if p.name.endswith("_test.py") or p.name.startswith("test_")]
    by_name = collections.defaultdict(list)
    for path in files:
        by_name[module_name(path)].append(str(path.relative_to(TESTS)))
    assert {name: paths for name, paths in by_name.items() if len(paths) > 1} == {}
