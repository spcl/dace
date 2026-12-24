# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Write ``golden.json``: every case of :func:`cases` decided by the Lean definition of its premise kind
(``dace/premises/Premises.lean``). ``premises_test.py`` checks each kind's Python ``holds`` against it, so CI needs no
Lean; rerun this script (it needs ``lean`` on PATH or in ``~/.elan/bin``) after changing a definition or a case.

    python tests/premises/golden.py
"""

import itertools
import json
import pathlib
import random
import shutil
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
LEAN_FILE = HERE.parents[1] / "dace" / "premises" / "Premises.lean"
GOLDEN = HERE / "golden.json"

Grid = list[list[int]]


def lists(rng: random.Random, count: int) -> list[list[int]]:
    out = [[], [0], [1, 1], [0, 1, 2], [2, 0, 1], [3, 2, 1], [-1, 0, 5], [-1, -1, 2]]
    while len(out) < count:
        out.append([rng.randint(-2, 6) for slot in range(rng.randint(1, 6))])
    return out


def grids(rng: random.Random, count: int, low: int, high: int) -> list[Grid]:
    shapes = [(rng.randint(1, 3), rng.randint(1, 4)) for draw in range(count)]
    return [[[rng.randint(low, high) for col in range(width)] for row in range(rows)] for rows, width in shapes]


def ints(values: list[int], kind: str = "Int") -> str:
    return f"[{', '.join(f'({x} : {kind})' for x in values)}]" if values else f"([] : List {kind})"


def rows(grid: Grid) -> str:
    return f"[{', '.join(ints(row) for row in grid)}]"


def option(value: int | None) -> str:
    return "none" if value is None else f"(some ({value} : Int))"


def case(kind: str, lean: str, inputs: dict[str, object], **args: object) -> dict:
    """One case: the kind stated of the first of ``inputs`` with ``args``, and the Lean term that decides it."""
    return {"kind": kind, "subject": next(iter(inputs)), "inputs": inputs, "args": args, "lean": f"Premise.{lean}"}


def symbol_cases() -> list[dict]:
    out = [case("small", f"Small 64 {s}", {"s": s}, below=64) for s in (0, 1, 5, 63, 64, 100)]
    for s, n in itertools.product((0, 3, 63, 64), (0, 4, 64, 128)):
        inputs = {"s": s, "n": n}
        out += [
            case("less_than", f"LessThan {n} {s}", inputs, bound="n"),
            case("much_less_than", f"MuchLess 64 {s} {n}", inputs, bound="n"),
            case("equal_to", f"EqualTo {n} {s}", inputs, value="n"),
            case("not_equal_to", f"NotEqualTo {n} {s}", inputs, value="n"),
            case("divisible_by", f"DivisibleBy {n} {s}", inputs, divisor="n"),
        ]
    return out


def vector_cases(rng: random.Random) -> list[dict]:
    out = []
    kinds = {"positive": "Positive", "nonnegative": "Nonnegative", "nondecreasing": "Nondecreasing"}
    for a in lists(rng, 40):
        for kind, lean in {**kinds, "permutation": "Permutation"}.items():
            out.append(case(kind, f"{lean} {ints(a)}", {"a": a}))
        for low, high in ((0, 3), (None, 3), (0, None)):
            out.append(case("bounded", f"Bounded {option(low)} {option(high)} {ints(a)}", {"a": a}, low=low, high=high))
        for low, high, sentinel in ((None, None, None), (None, None, -1), (0, 5, -1), (0, 5, None)):
            term = f"Injective {option(low)} {option(high)} {option(sentinel)} {ints(a)}"
            out.append(case("injective", term, {"a": a}, low=low, high=high, sentinel=sentinel))
        b = [rng.randint(0, 1) for entry in a]
        out.append(case("unique_pairs", f"UniquePairs {ints(a)} {ints(b)}", {"a": a, "b": b}, second="b"))
        out.append(case("color_injective", f"UniquePairs {ints(a)} {ints(b)}", {"a": a, "b": b}, color="b"))
    for draw in range(30):
        a = list(itertools.accumulate(rng.randint(0, 4) for start in range(rng.randint(1, 5))))
        out.append(case("disjoint_segments", f"DisjointSegments (fun _ => 2) {ints(a)}", {"a": a}, width=2))
        term = f"DisjointSegments (fun x => Int.ofNat x + 1) {ints(a)}"
        out.append(case("disjoint_segments", term, {"a": a}, width="x + 1", element="x"))
    return out


def matrix_cases(rng: random.Random) -> list[dict]:
    kinds = {
        "nondecreasing_last_axis": "NondecreasingRows",
        "injective_first_axis": "InjectiveColumns",
        "injective_last_axis": "InjectiveRows",
        "zero_tail": "ZeroTail",
    }
    out = [
        case(kind, f"{lean} {rows(grid)}", {"a": grid}) for grid in grids(rng, 40, 0, 3) for kind, lean in kinds.items()
    ]
    for draw in range(20):
        n = rng.randint(1, 3)
        square = [[rng.randint(0, 1) for q in range(n)] for p in range(n)]
        if draw % 2:
            square = [[square[min(p, q)][max(p, q)] for q in range(n)] for p in range(n)]
        out.append(case("symmetric_last_two_axes", f"SymmetricMatrix {rows(square)}", {"a": square}))
    # A ring of n entities with neighbours at +-step is symmetric; one changed slot mostly is not
    for draw in range(30):
        n, step = rng.randint(1, 6), rng.randint(0, 3)
        table = [[(e + step) % n for e in range(n)], [(e - step) % n for e in range(n)]]
        if draw % 3 == 0:
            table[rng.randint(0, 1)][rng.randrange(n)] = rng.randint(-1, n)
        lean = f"SymmetricAdjacency {rows(table)}"
        out.append(case("symmetric_adjacency", lean, {"a": table}))
        if n % 2 == 0:
            split = {
                name: [[[of(x) for x in row[at : at + n // 2]] for at in (0, n // 2)] for row in table]
                for name, of in (("a", lambda x: x % (n // 2)), ("b", lambda x: x // (n // 2)))
            }
            out.append(case("symmetric_adjacency", lean, split, block="b"))
    return out


def sparse_cases(rng: random.Random) -> list[dict]:
    out = []
    for draw in range(40):
        ptr = [0, *itertools.accumulate(rng.randint(0, 3) for row in range(rng.randint(1, 4)))]
        idx = [rng.randint(0, 3) for entry in range(ptr[-1])]
        if rng.random() < 0.2:
            ptr[0] = 1
        term = f"SegmentInjective {ints(idx)} {ints(ptr)}"
        out.append(case("segment_injective", term, {"i": idx, "p": ptr}, segments="p"))
    # A lower triangular pattern with its true levels, some of them disturbed
    for draw in range(40):
        n = rng.randint(1, 5)
        columns = [sorted({c for c in range(r) if rng.random() < 0.4} | {r}) for r in range(n)]
        depth: list[int] = []
        for r in range(n):
            depth.append(1 + max((depth[c] for c in columns[r] if c != r), default=-1))
        order = sorted(range(n), key=lambda r: depth[r])
        levels = [sum(d < level for d in depth) for level in range(max(depth) + 2)]
        if draw % 3 == 1:
            order.reverse()
        elif draw % 3 == 2:
            levels = [0, n]
        indptr = [0, *itertools.accumulate(len(cols) for cols in columns)]
        indices = [c for cols in columns for c in cols]
        inputs = {"order": order, "levels": levels, "indptr": indptr, "indices": indices}
        term = " ".join(["LevelSchedule", *(ints(values) for values in inputs.values())])
        out.append(case("level_schedule", term, inputs, levels="levels", indptr="indptr", indices="indices"))
    return out


def grid_cases(rng: random.Random) -> list[dict]:
    out = []
    for draw in range(30):
        n, m = rng.randint(1, 4), rng.randint(1, 4)
        negative = {p: (-(p // m) % n) * m + -(p % m) % m for p in range(n * m)}
        plus = [p for p in negative if p <= negative[p] or draw % 5 == 1]
        minus = [negative[p] for p in plus]
        if draw % 5 == 2:
            minus[rng.randrange(len(minus))] = rng.randrange(n * m)
        imag = [0 if p == negative[p] and draw % 5 != 3 else 1 for p in plus]
        term = f"Hermitian [{n}, {m}] {ints(plus, 'Nat')} {ints(minus, 'Nat')} {ints(imag)}"
        inputs = {"a": imag, "plus": plus, "minus": minus, "n": n}
        out.append(case("hermitian", term, inputs, plus="plus", minus="minus", grid=["n", m]))
    return out


def cases() -> list[dict]:
    rng = random.Random(0)
    return [*symbol_cases(), *vector_cases(rng), *matrix_cases(rng), *sparse_cases(rng), *grid_cases(rng)]


def main() -> None:
    lean = shutil.which("lean") or str(pathlib.Path.home() / ".elan" / "bin" / "lean")
    table = cases()
    with tempfile.TemporaryDirectory() as tmp:
        script = pathlib.Path(tmp) / "Golden.lean"
        body = LEAN_FILE.read_text() + "\n" + "\n".join(f"#eval decide ({case['lean']})" for case in table) + "\n"
        script.write_text(body)
        lines = subprocess.run([lean, "-j1", str(script)], check=True, capture_output=True, text=True).stdout.split()
    if len(lines) != len(table):
        raise RuntimeError(f"Lean printed {len(lines)} verdicts for {len(table)} cases")
    for decided, verdict in zip(table, lines):
        decided["holds"] = verdict == "true"
    GOLDEN.write_text(json.dumps(table, indent=1) + "\n")
    print(f"{GOLDEN}: {len(table)} cases")


if __name__ == "__main__":
    main()
