# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Read-only scalar argument binding in the readable CPU generator."""

import numpy as np

import dace
from tests.codegen.readable.common import EXPERIMENTAL, LEGACY, generated_code, run_isolated, use_implementation

N = dace.symbol("N")
BY_REF = "const double& "
BY_VALUE = "const double "


def scalar_argument_sdfg(name: str) -> dace.SDFG:
    """``out[j] *= sc`` through a nested SDFG with a read-only scalar argument."""
    inner = dace.SDFG("inner")
    inner.add_scalar("sc", dace.float64)
    inner.add_array("io", [N], dace.float64)
    state = inner.add_state()
    entry, exit_node = state.add_map("m", {"j": "0:N"})
    tasklet = state.add_tasklet("scale", {"v", "s"}, {"w"}, "w = v * s")
    state.add_memlet_path(state.add_read("io"), entry, tasklet, dst_conn="v", memlet=dace.Memlet("io[j]"))
    state.add_memlet_path(state.add_read("sc"), entry, tasklet, dst_conn="s", memlet=dace.Memlet("sc[0]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("io"), src_conn="w", memlet=dace.Memlet("io[j]"))

    sdfg = dace.SDFG(name)
    sdfg.add_array("o", [N], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    init = sdfg.add_state("init")
    make = init.add_tasklet("make", {}, {"r"}, "r = 3.0")
    init.add_edge(make, "r", init.add_access("tmp"), None, dace.Memlet("tmp[0]"))
    use = sdfg.add_state_after(init, "use")
    nested = use.add_nested_sdfg(inner, {"sc", "io"}, {"io"}, symbol_mapping={"N": N})
    nested.no_inline = True
    use.add_edge(use.add_read("tmp"), None, nested, "sc", dace.Memlet("tmp[0]"))
    use.add_edge(use.add_read("o"), None, nested, "io", dace.Memlet("o[0:N]"))
    use.add_edge(nested, "io", use.add_write("o"), None, dace.Memlet("o[0:N]"))
    sdfg.validate()
    return sdfg


def generate(implementation: str, sdfg: dace.SDFG | None = None) -> str:
    sdfg = sdfg if sdfg is not None else scalar_argument_sdfg(f"abi_{implementation}")
    with use_implementation(implementation):
        return generated_code(sdfg)


def scalar_declaration(code: str) -> str:
    return next(
        line.strip() for line in code.splitlines() if "inner" in line and "const double" in line and "sc" in line
    )


def test_readable_scalar_abi_is_const_by_value():
    declaration = scalar_declaration(generate(EXPERIMENTAL))
    assert BY_VALUE in declaration and BY_REF not in declaration


def test_legacy_scalar_abi_remains_const_by_reference():
    assert BY_REF in scalar_declaration(generate(LEGACY))


def test_readable_scalar_abi_matches_legacy():

    def run(implementation: str):

        def build_and_run():
            with use_implementation(implementation):
                compiled = scalar_argument_sdfg(f"abi_run_{implementation}").compile()
            output = np.arange(16, dtype=np.float64)
            compiled(o=output, N=16)
            return {"o": output}

        return run_isolated(build_and_run)

    legacy = run(LEGACY)
    readable = run(EXPERIMENTAL)
    np.testing.assert_array_equal(readable["o"], legacy["o"])
    np.testing.assert_array_equal(readable["o"], np.arange(16, dtype=np.float64) * 3)


if __name__ == "__main__":
    test_readable_scalar_abi_is_const_by_value()
    test_legacy_scalar_abi_remains_const_by_reference()
    test_readable_scalar_abi_matches_legacy()
