# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Write ``golden.json``: every case of :data:`CASES` decided by the Lean definition of its premise kind
(``dace/premises/Premises.lean``). ``premises_test.py`` checks each kind's Python ``holds`` against it, so CI needs no
Lean; rerun this script (it needs ``lean`` on PATH or in ``~/.elan/bin``) after changing a definition or a case.

    python tests/premises/golden.py
"""

import json
import pathlib
import random
import shutil
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
LEAN_FILE = HERE.parents[1] / "dace" / "premises" / "Premises.lean"
GOLDEN = HERE / "golden.json"


def lists(rng: random.Random, count: int) -> list[list[int]]:
    out = [[], [0], [1, 1], [0, 1, 2], [2, 0, 1], [3, 2, 1], [-1, 0, 5]]
    while len(out) < count:
        n = rng.randint(1, 6)
        out.append([rng.randint(-2, 6) for slot in range(n)])
    return out


def cases() -> list[dict]:
    """One dict per case: kind, the Python arguments (``subjects`` by name and ``args``), and the Lean term."""
    rng = random.Random(0)
    out: list[dict] = [
        {"kind": "small", "inputs": {"s": s}, "args": {"below": 64}, "lean": f"Premise.Small 64 {s}"}
        for s in (0, 1, 5, 63, 64, 100)
    ]
    for a in lists(rng, 40):
        term = f"[{', '.join(f'({x} : Int)' for x in a)}]" if a else "([] : List Int)"
        for kind, lean in (
            ("positive", "Positive"),
            ("nonnegative", "Nonnegative"),
            ("nondecreasing", "Nondecreasing"),
            ("injective", "Injective"),
            ("permutation", "Permutation"),
        ):
            out.append({"kind": kind, "inputs": {"a": a}, "args": {}, "lean": f"Premise.{lean} {term}"})
        out.append(
            {
                "kind": "bounded",
                "inputs": {"a": a},
                "args": {"low": 0, "high": 3},
                "lean": f"Premise.Bounded 0 3 {term}",
            }
        )
    for draw in range(20):
        width = rng.randint(1, 4)
        grid = [[rng.randint(-1, 3) for col in range(width)] for row in range(rng.randint(1, 3))]
        term = "[" + ", ".join("[" + ", ".join(f"({x} : Int)" for x in row) + "]" for row in grid) + "]"
        out.append(
            {
                "kind": "nondecreasing_last_axis",
                "inputs": {"a": grid},
                "args": {},
                "lean": f"Premise.NondecreasingRows {term}",
            }
        )
    for draw in range(40):
        rows = rng.randint(1, 4)
        sizes = [rng.randint(0, 3) for row in range(rows)]
        ptr = [0]
        for size in sizes:
            ptr.append(ptr[-1] + size)
        if rng.random() < 0.2:
            ptr[0] = 1
        idx = [rng.randint(0, 3) for entry in range(ptr[-1])]
        lp = f"[{', '.join(f'({x} : Int)' for x in ptr)}]"
        li = f"[{', '.join(f'({x} : Int)' for x in idx)}]" if idx else "([] : List Int)"
        out.append(
            {
                "kind": "segment_injective",
                "inputs": {"i": idx, "p": ptr},
                "args": {},
                "lean": f"Premise.SegmentInjective {li} {lp}",
            }
        )
    return out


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
    for case, verdict in zip(table, lines):
        case["holds"] = verdict == "true"
    GOLDEN.write_text(json.dumps(table, indent=1) + "\n")
    print(f"{GOLDEN}: {len(table)} cases")


if __name__ == "__main__":
    main()
