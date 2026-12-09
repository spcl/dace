# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Top-level and method definitions that no other code names: candidates for deletion.

Usage: python unused.py <repo> <main-paths-file> [<other repo or dir> ...] > unused.md

A definition is unused when its name occurs as a token only at its own definition, across the repo's Python files
and every extra tree given (helper repos that import DaCe). Dunder methods, test functions and names a string could
reach (registered properties, ``implementations`` maps) need a look before deleting: the report lists, it never
decides.
"""

import ast
import io
import pathlib
import subprocess
import sys
import tokenize
from collections import Counter


def tokens_of(path: pathlib.Path, counts: Counter) -> None:
    try:
        for tok in tokenize.generate_tokens(io.StringIO(path.read_text(errors="replace")).readline):
            if tok.type == tokenize.NAME:
                counts[tok.string] += 1
            elif tok.type == tokenize.STRING:
                # names reached through strings: getattr, registries, entry points
                for word in tok.string.replace(".", " ").replace("'", " ").replace('"', " ").split():
                    if word.isidentifier():
                        counts[word] += 1
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass


def main() -> None:
    repo = pathlib.Path(sys.argv[1])
    on_main = set(pathlib.Path(sys.argv[2]).read_text().split())
    extra = [pathlib.Path(p) for p in sys.argv[3:]]
    files = subprocess.run(["git", "-C", str(repo), "ls-files", "*.py"], capture_output=True, text=True).stdout.split()
    counts: Counter = Counter()
    for name in files:
        tokens_of(repo / name, counts)
    for tree in extra:
        for path in tree.rglob("*.py"):
            if ".venv" not in path.parts and "site-packages" not in path.parts:
                tokens_of(path, counts)
    for suffix in ("*.yml", "*.yaml", "*.toml", "*.cfg", "*.json"):
        for path in repo.rglob(suffix):
            if ".git" not in path.parts:
                for word in path.read_text(errors="replace").replace(".", " ").replace(":", " ").split():
                    if word.isidentifier():
                        counts[word] += 1

    dead: list[tuple[int, str, int, str]] = []
    for name in files:
        if not name.startswith("dace/") or name in on_main:
            continue
        try:
            tree = ast.parse((repo / name).read_text(errors="replace"))
        except SyntaxError:
            continue
        defs = [(n, None) for n in tree.body]
        defs += [(m, n) for n in tree.body if isinstance(n, ast.ClassDef) for m in n.body]
        for node, owner in defs:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            ident = node.name
            if ident.startswith("__") or ident.startswith("test"):
                continue
            if owner is not None and ident in (
                "apply",
                "can_be_applied",
                "expressions",
                "apply_pass",
                "modifies",
                "should_reapply",
                "depends_on",
                "expansion",
                "annotates_memlets",
                "match_to_str",
                "free_symbols",
                "validate",
                "generate_code",
            ):
                continue
            if counts[ident] <= 1:
                size = (node.end_lineno or node.lineno) - node.lineno + 1
                where = f"{owner.name}." if owner is not None else ""
                dead.append((size, name, node.lineno, where + ident))
    dead.sort(reverse=True)
    print("# Unreferenced definitions in extended-only files\n")
    print(f"{len(dead)} definitions, {sum(d[0] for d in dead)} lines\n")
    for size, name, line, ident in dead:
        print(f"- {size} lines: {name}:{line} {ident}")


if __name__ == "__main__":
    main()
