# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Read-only scalar argument binding in the readable CPU generator."""

import numpy as np
import pytest

import dace
from tests.codegen.readable.common import EXPERIMENTAL, LEGACY, assert_bit_exact, code_for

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


def scalar_declaration(code: str) -> str:
    return next(
        line.strip() for line in code.splitlines() if "inner" in line and "const double" in line and "sc" in line
    )


@pytest.mark.parametrize("implementation, by_value", [(EXPERIMENTAL, True), (LEGACY, False)])
def test_scalar_abi(implementation, by_value):
    declaration = scalar_declaration(code_for(scalar_argument_sdfg, f"abi_{implementation}", implementation))
    assert (BY_REF not in declaration and BY_VALUE in declaration) == by_value, declaration


def test_readable_scalar_abi_matches_legacy():
    experimental = assert_bit_exact(scalar_argument_sdfg, "abi_run", dict(o=np.arange(16, dtype=np.float64), N=16))[1]
    np.testing.assert_array_equal(experimental["o"], np.arange(16, dtype=np.float64) * 3)


if __name__ == "__main__":
    test_scalar_abi(EXPERIMENTAL, True)
    test_scalar_abi(LEGACY, False)
    test_readable_scalar_abi_matches_legacy()
