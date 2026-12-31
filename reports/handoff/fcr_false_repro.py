"""Wrong result with frontend.function_call_regions=False: a callback and a ``return`` in a loop, two calls deep.
Run with PYTHONPATH=<repo>. The exit status is 1 if a result differs from Python."""

import sys
import warnings

import numpy as np

import dace

warnings.simplefilter("ignore")
CALLS = []


def note():
    CALLS.append(1)


def hidden():  # Opaque for the frontend, so that it becomes a callback
    return eval("note()", globals())


def loop(A):
    for i in range(3):
        hidden()
        if A[0] > 3:
            return
        A += 1


def middle(A):  # Necessary: calling ``loop`` directly from the program is correct
    loop(A)


def program(A: dace.float64[4]):
    middle(A)


def run(function):
    CALLS.clear()
    A = np.full(4, 5.0)
    function(A)
    return A.tolist(), len(CALLS)


expected = run(program)
print("Python                     ", *expected)
failed = False
for regions in (False, True):
    with dace.config.set_temporary("frontend", "function_call_regions", value=regions):
        result = run(dace.program(program))
    failed |= result != expected
    print(f"function_call_regions={regions!s:5}", *result, "SAME" if result == expected else "DIFFERENT")
sys.exit(failed)
