# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The readable generator's fixed length-one-array conversion and its ABI boundaries."""

import numpy as np
import pytest

import dace
from tests.codegen.readable.common import EXPERIMENTAL, LEGACY, assert_bit_exact, code_for


def length_one_sdfg(name: str) -> dace.SDFG:
    """Add a signature scalar through a length-one transient buffer."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("inp", [1], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    init = sdfg.add_state("init")
    init.add_nedge(init.add_read("inp"), init.add_access("tmp"), dace.Memlet("tmp[0]"))
    finish = sdfg.add_state_after(init, "finish")
    entry, exit_node = finish.add_map("m", {"i": "0:1"})
    tasklet = finish.add_tasklet("add", {"a", "b"}, {"o"}, "o = a + b")
    finish.add_memlet_path(finish.add_read("inp"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("inp[i]"))
    finish.add_memlet_path(finish.add_access("tmp"), entry, tasklet, dst_conn="b", memlet=dace.Memlet("tmp[i]"))
    finish.add_memlet_path(tasklet, exit_node, finish.add_write("out"), src_conn="o", memlet=dace.Memlet("out[i]"))
    sdfg.validate()
    return sdfg


def test_default_implementation_is_legacy():
    assert dace.Config.get_default("compiler", "cpu", "implementation") == LEGACY


def test_readable_codegen_keeps_cuda_arguments():
    before = dace.Config.get("compiler", "cuda", "args")
    code_for(length_one_sdfg, "cuda_args_unchanged")
    assert dace.Config.get("compiler", "cuda", "args") == before


@pytest.mark.parametrize(
    "implementation, declaration, absent",
    [(EXPERIMENTAL, "double tmp;", "double *tmp;"), (LEGACY, "double *tmp;", "double tmp;")],
)
def test_length_one_transient(implementation, declaration, absent):
    """Only the readable generator makes ``tmp`` a scalar; the signature keeps its arrays."""
    name = f"length_one_{implementation}"
    code = code_for(length_one_sdfg, name, implementation)
    assert declaration in code and absent not in code and "double* __restrict__ tmp =" not in code, code
    signature = (
        f"__program_{name}_internal({name}_state_t*__state, double * __restrict__ inp, double * __restrict__ out)"
    )
    assert signature in code, code


def test_scalarized_codegen_matches_legacy():
    experimental = assert_bit_exact(length_one_sdfg, "scalarize_run", dict(inp=np.array([3.5]), out=np.zeros(1)))[1]
    assert np.array_equal(experimental["out"], [7.0])


if __name__ == "__main__":
    test_default_implementation_is_legacy()
    test_readable_codegen_keeps_cuda_arguments()
    for implementation, declaration, absent in [
        (EXPERIMENTAL, "double tmp;", "double *tmp;"),
        (LEGACY, "double *tmp;", "double tmp;"),
    ]:
        test_length_one_transient(implementation, declaration, absent)
    test_scalarized_codegen_matches_legacy()
