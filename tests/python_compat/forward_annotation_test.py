# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""DaCe supports Python 3.12, which evaluates a function's annotations when the ``def`` runs. A module-level function
annotated with a class defined further down its module imports on Python 3.14 (lazy annotations) and raises
``NameError`` on 3.12. CI runs 3.14, so this scans the source instead of importing it."""

import ast
import pathlib

import dace

DACE_ROOT = pathlib.Path(dace.__file__).parent
THIRD_PARTY = DACE_ROOT / "external"


def annotation_names(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Bare names in the unquoted annotations of ``function``'s parameters and return."""
    args = function.args
    annotations = [
        a.annotation for a in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg] if a
    ]
    annotations.append(function.returns)
    return {n.id for a in annotations if a is not None for n in ast.walk(a) if isinstance(n, ast.Name)}


def forward_annotations(path: pathlib.Path) -> list[str]:
    """``line: name`` for each module-level annotation naming a class the module defines only later."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    class_lines = {node.name: node.lineno for node in tree.body if isinstance(node, ast.ClassDef)}
    return [
        f"{path.relative_to(DACE_ROOT)}:{node.lineno}: {name}"
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for name in sorted(annotation_names(node))
        if class_lines.get(name, 0) > node.lineno
    ]


def test_no_module_level_annotation_names_a_class_defined_later():
    own_sources = [path for path in sorted(DACE_ROOT.rglob("*.py")) if not path.is_relative_to(THIRD_PARTY)]
    offenders = [hit for path in own_sources for hit in forward_annotations(path)]
    assert not offenders, "quote these annotations, Python 3.12 evaluates them at def time:\n" + "\n".join(offenders)


if __name__ == "__main__":
    test_no_module_level_annotation_names_a_class_defined_later()
