# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``1 << s`` and ``ipow(2, k)`` of a 64-bit count are computed in 64 bits, as in Python and NumPy."""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.codegen import cpf
from tests.codegen.cpf.conftest import build_standalone, call_standalone


@dace.program
def shift_by_argument(A: dace.int64[1], s: dace.int64):
    A[0] = 1 << s


@dace.program
def shift_by_narrow_argument(A: dace.int64[1], s: dace.int32):
    A[0] = 1 << s


# Reproducer (never remove): ``1 << s`` with an int64 s was computed in 32 bits, 1 << 40 gave 256 (1.2.1)
def test_a_literal_shifted_by_a_64_bit_count_keeps_64_bits():
    A = np.zeros(1, np.int64)
    shift_by_argument(A=A, s=40)
    assert A[0] == 1 << 40


def test_a_literal_shifted_by_a_32_bit_count_is_printed_as_written():
    code = shift_by_narrow_argument.to_sdfg(simplify=True).generate_code()[0].clean_code
    assert "(1 << " in code


def in_a_kernel_free_tasklet(name: str, value: symbolic.SymbolicType) -> dace.SDFG:
    """``A[0] = value`` for a ``value`` of the int64 symbol ``k``."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_array("A", [1], dace.int64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "value",
        {"i": "0:1"},
        {},
        f"o = {symbolic.symstr(value)}",
        {"o": dace.Memlet("A[i]")},
        external_edges=True,
    )
    return sdfg


def test_an_integer_power_of_a_literal_takes_the_type_of_its_64_bit_count():
    k = dace.symbol("k", dace.int64, nonnegative=True)
    A = np.zeros(1, np.int64)
    in_a_kernel_free_tasklet("literal_ipow", symbolic.ipow(2, k))(A=A, k=40)
    assert A[0] == 1 << 40


# Reproducer (never remove): ``ipow(2, k)`` of an int64 k was 32-bit in the standalone CPF helpers
@pytest.mark.parametrize("language", ["c++", "c"])
def test_an_integer_power_of_a_literal_keeps_64_bits_in_a_standalone_unit(language):
    k = dace.symbol("k", dace.int64, nonnegative=True)
    name = f"standalone_ipow_{len(language)}"
    rendering = cpf.render(in_a_kernel_free_tasklet(name, symbolic.ipow(2, k)), language=language)
    A = np.zeros(1, np.int64)
    call_standalone(build_standalone(rendering.code, name, language=language), rendering.sdfg, {"A": A, "k": 40})
    assert A[0] == 1 << 40


# Reproducer (never remove): ``1 << n`` in a memlet index or an array size with an int64 symbol was 32-bit
@pytest.mark.parametrize("transient", [False, True])
def test_a_literal_shifted_by_a_64_bit_symbol_in_an_index_or_a_size_keeps_64_bits(transient):
    sdfg = dace.SDFG(f"shifted_index_{int(transient)}")
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_array("A", ["1 << n"], dace.float64, transient=transient)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    state.add_nedge(state.add_read("A"), state.add_write("B"), dace.Memlet("A[(1 << n) - 1]"))
    code = sdfg.generate_code()[0].clean_code
    assert "1 << n" not in code
    assert "int64(1) << n" in code.replace("_t(1)", "(1)")


if __name__ == "__main__":
    test_a_literal_shifted_by_a_64_bit_count_keeps_64_bits()
    test_a_literal_shifted_by_a_32_bit_count_is_printed_as_written()
    test_an_integer_power_of_a_literal_takes_the_type_of_its_64_bit_count()
    for language in ("c++", "c"):
        test_an_integer_power_of_a_literal_keeps_64_bits_in_a_standalone_unit(language)
    for transient in (False, True):
        test_a_literal_shifted_by_a_64_bit_symbol_in_an_index_or_a_size_keeps_64_bits(transient)
