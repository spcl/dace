# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Legacy CUDA codegen keeps C's ``%`` for symbolic modulo instead of wrapping it in ``c_mod``."""

import sympy

import dace
import dace.codegen.targets.cuda


def build_symbolic_modulo_sdfg():
    sdfg = dace.SDFG("legacy_cuda_symbolic_modulo")
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({dace.symbolic.Predicate.POSITIVE}))
    sdfg.add_array("A", ["N"], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state(is_start_block=True)
    state.add_mapped_tasklet(
        "fill",
        {"i": "0:N % 4"},
        {},
        "a = 1.0",
        {"a": dace.Memlet("A[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def test_legacy_cuda_generated_symbolic_modulo_uses_c_operator():
    sdfg = build_symbolic_modulo_sdfg()
    with (
        dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"),
        dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"),
        dace.config.set_temporary("compiler", "cuda", "chiplet_number", value=1),
        dace.config.set_temporary("compiler", "cuda", "default_block_size", value="32,1,1"),
    ):
        code = next(obj.clean_code for obj in sdfg.generate_code() if obj.title == "CUDA")
    assert "(N % 4)" in code
    assert "c_mod(N, 4)" not in code


def test_topy_preserves_c_operator_for_symbolic_modulo_scalar_and_list():
    expr = sympy.Mod(sympy.Symbol("N", integer=True, nonnegative=True), 4)
    assert dace.codegen.targets.cuda._topy(expr) == "(N % 4)"
    assert dace.codegen.targets.cuda._topy([expr]) == ["(N % 4)"]


if __name__ == "__main__":
    test_legacy_cuda_generated_symbolic_modulo_uses_c_operator()
    test_topy_preserves_c_operator_for_symbolic_modulo_scalar_and_list()
