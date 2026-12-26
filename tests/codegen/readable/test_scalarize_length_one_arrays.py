# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The readable generator's fixed length-one-array conversion and its ABI boundaries."""

import numpy as np
import pytest

import dace
from tests.codegen.readable.conftest import (
    EXPERIMENTAL,
    LEGACY,
    assert_outputs_equivalent,
    generated_code,
    run_isolated,
    use_implementation,
)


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


def code_for(name: str, implementation: str) -> str:
    with use_implementation(implementation):
        return generated_code(length_one_sdfg(name))


def run(name: str, implementation: str) -> dict[str, np.ndarray]:
    def build_and_run() -> dict[str, np.ndarray]:
        with use_implementation(implementation):
            compiled = length_one_sdfg(name).compile()
        out = np.zeros(1)
        compiled(inp=np.array([3.5]), out=out)
        return {"out": out}

    return run_isolated(build_and_run)


def test_default_implementation_is_readable():
    assert dace.Config.get_default("compiler", "cpu", "implementation") == EXPERIMENTAL


def test_readable_codegen_keeps_cuda_arguments():
    before = dace.Config.get("compiler", "cuda", "args")
    code_for("cuda_args_unchanged", EXPERIMENTAL)
    assert dace.Config.get("compiler", "cuda", "args") == before


@pytest.mark.parametrize(
    "implementation, declaration, absent",
    [(EXPERIMENTAL, "double tmp;", "double *tmp;"), (LEGACY, "double *tmp;", "double tmp;")],
)
def test_length_one_transient(implementation, declaration, absent):
    """Only the readable generator makes ``tmp`` a scalar; the signature keeps its arrays."""
    name = f"length_one_{implementation}"
    code = code_for(name, implementation)
    assert declaration in code and absent not in code and "double* __restrict__ tmp =" not in code, code
    signature = (
        f"__program_{name}_internal({name}_state_t*__state, double * __restrict__ inp, double * __restrict__ out)"
    )
    assert signature in code, code


def test_scalarized_codegen_matches_legacy():
    legacy, experimental = run("scalarize_run_legacy", LEGACY), run("scalarize_run_readable", EXPERIMENTAL)
    assert_outputs_equivalent(legacy, experimental, "cpu", "scalarize_run")
    assert np.array_equal(experimental["out"], [7.0])
