# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Complex scalars as arguments of programs, and as arguments and results of callbacks."""

import numpy as np

import dace

Z = 1 - 2j
W = np.complex64(3 + 4j)


def test_complex_scalar_arguments():
    sdfg = dace.SDFG("complex_scalar_arguments")
    sdfg.add_array("result", [2], dace.complex128)
    sdfg.add_scalar("before", dace.int32)
    sdfg.add_scalar("z", dace.complex128)
    sdfg.add_scalar("w", dace.complex64)
    sdfg.add_scalar("factor", dace.float64)
    state = sdfg.add_state()
    for index, name in enumerate(("z", "w")):
        code = f"out = dace.complex128({name}_in) * factor_in + dace.complex128(before_in)"
        tasklet = state.add_tasklet(f"compute_{name}", {f"{name}_in", "factor_in", "before_in"}, {"out"}, code)
        for argument in (name, "factor", "before"):
            memlet = dace.Memlet(f"{argument}[0]")
            state.add_edge(state.add_read(argument), None, tasklet, f"{argument}_in", memlet)
        state.add_edge(tasklet, "out", state.add_write("result"), None, dace.Memlet(f"result[{index}]"))
    result = np.zeros(2, np.complex128)
    sdfg(result=result, before=7, z=Z, w=W, factor=2.5)
    assert np.allclose(result, [Z * 2.5 + 7, W * 2.5 + 7])


def test_complex_callback():
    def add(z, w) -> dace.complex128:
        return complex(z) + complex(w)

    @dace.program
    def program(z: dace.complex128, w: dace.complex64, result: dace.complex128[1]):
        total: dace.complex128 = add(z, w)
        result[0] = total

    result = np.zeros(1, np.complex128)
    program(Z, W, result)
    assert result[0] == Z + W


if __name__ == "__main__":
    test_complex_scalar_arguments()
    test_complex_callback()
