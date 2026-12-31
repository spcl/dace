"""Minimal reproductions of defects that were found while finishing the two remaining items and were not fixed.
Run with PYTHONPATH=<repo> and DACE_frontend_strict_fallback=1. Each part prints what happens and what Python does."""

import traceback
import warnings

import numpy as np

import dace

warnings.simplefilter("ignore")


def report(label: str, run) -> None:
    try:
        print(label, run())
    except Exception as error:  # Shows any failure of the program
        location = traceback.extract_tb(error.__traceback__)[-1]
        print(
            label,
            f"{type(error).__name__}: {str(error)[:120]} ({location.filename.rsplit('/', 1)[-1]}:{location.lineno})",
        )


# 1. A return in a loop with use_explicit_cf=False (a debug mode): the loop does not run. Python: [3.0, 3.0, 3.0, 3.0]
@dace.program(use_explicit_cf=False)
def flat_return(A: dace.float64[4]):
    for i in range(3):
        if A[0] > 3:
            return
        A += 1


def run_flat_return() -> list:
    A = np.zeros(4)
    flat_return(A)
    return A.tolist()


report("1. use_explicit_cf=False, return in a loop:", run_flat_return)


# 2. A function with a callback that is called in a map, with function_call_regions=False. Python: [1.0, 1.0, 1.0, 1.0]
def opaque() -> None:
    eval("None")


def add_one(B):
    opaque()
    B += 1


def call_in_map(A: dace.float64[4]):
    for i in dace.map[0:2]:
        add_one(A[2 * i : 2 * i + 2])


def run_call_in_map() -> list:
    A = np.zeros(4)
    with dace.config.set_temporary("frontend", "function_call_regions", value=False):
        dace.program(call_in_map)(A)
    return A.tolist()


report("2. callback in a function called in a map, function_call_regions=False:", run_call_in_map)


# 3. np.linalg.solve with a vector as the right-hand side, on a machine with LAPACK (both frontends). Python: True
def solve(S: dace.float64[3, 3]):
    b = np.array([1.0, 2.0, 3.0])
    return np.linalg.solve(S, b)


def run_solve() -> bool:
    S = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    return bool(np.allclose(dace.program(solve)(S.copy()), np.linalg.solve(S, [1.0, 2.0, 3.0])))


report("3. np.linalg.solve(S, b) with a vector b:", run_solve)


# 4. With function_call_regions=False, the slice check of a function that is called in a loop stays in the nested SDFG
N = dace.symbol("N")


@dace.program
def checked_sum(A: dace.float64[N], n: dace.int64):
    return A[:n].sum()


def call_in_loop(A: dace.float64[N], B: dace.float64[4], ends: dace.int64[4]):
    for i in range(4):
        B[i] = checked_sum(A, ends[i])


def run_call_in_loop() -> list[int]:
    counts = []
    for regions in (True, False):
        with dace.config.set_temporary("frontend", "function_call_regions", value=regions):
            sdfg = dace.program(call_in_loop).to_sdfg(simplify=False)
        tasklets = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.Tasklet)]
        counts.append(sum(node.side_effects is True for node in tasklets))
    return counts


report("4. tasklets with side effects, function_call_regions True and False (expected: [0, 0]):", run_call_in_loop)
